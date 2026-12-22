import json
import unittest
from unittest.mock import patch

import httpx
from fastapi import HTTPException

from backend.main import ChatLimit, create_app


class AppTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, provider=None):
        app = create_app(
            api_key="test-token" if provider else "",
            transport=httpx.MockTransport(provider) if provider else None,
        )
        await self.enterAsyncContext(app.router.lifespan_context(app))
        return await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ))

    async def test_static_pages_and_security_headers(self):
        client = await self.start()
        for path in ("/", "/index.html", "/projects.html", "/app.js", "/styles.css", "/favicon.svg"):
            response = await client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])
            self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual((await client.get("/health")).json(), {"status": "ok"})
        for path in ("/backend/.env", "/project-card.html", "/data/projects.json", "/docs"):
            self.assertEqual((await client.get(path)).status_code, 404)

    async def test_local_answers(self):
        client = await self.start()
        for question, expected in (
            ("What projects has Prajwal built?", "Mining Industry"),
            ("What is Prajwal’s tech stack?", "PostgreSQL"),
            ("What is Prajwal’s work experience?", "Software Developer Intern"),
            ("Who is Prajwal?", "2026"),
            ("How does Face AI work?", "0.79 seconds"),
            ("What runs on the Raspberry Pi?", "7–9 FPS"),
            ("Order recorder", "installations"),
            ("What’s the weather?", "I can help"),
            ("Certifications?", "hasn’t listed"),
        ):
            response = await client.post("/chat", json={"question": question})
            self.assertEqual(response.status_code, 200)
            self.assertIn(expected, response.json()["response"])
            self.assertFalse(response.json()["generated"])
            self.assertEqual(response.headers["cache-control"], "no-store")

    async def test_catalog_and_chat_share_project_names(self):
        import re
        from urllib.parse import unquote

        client = await self.start()
        page = await client.get("/projects.html")
        links = re.findall(r'href="/#project=([^"]+)"', page.text)
        self.assertGreaterEqual(len(links), 6)
        for slug in links:
            name = unquote(slug)
            response = await client.post("/chat", json={"question": f"Tell me about {name}"})
            self.assertEqual(response.json()["sources"], [name])

    async def test_invalid_questions_do_not_echo_input(self):
        client = await self.start()
        for payload in ({}, [], {"question": 42}, {"question": "   "},
                        {"question": "private" * 150}, {"question": "private\x00"},
                        {"question": "private", "role": "system"}):
            result = await client.post("/chat", json=payload)
            self.assertEqual(result.status_code, 422)
            self.assertNotIn("private", result.text)
        bad = await client.post("/chat", content=b"{", headers={"content-type": "application/json"})
        self.assertEqual(bad.status_code, 422)

    async def test_request_boundaries(self):
        client = await self.start()
        self.assertEqual((await client.post("/chat?question=hi")).status_code, 415)
        rejected = await client.post("/chat", json={"question": "Hi"},
                                     headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(rejected.status_code, 403)
        self.assertNotIn("access-control-allow-origin", rejected.headers)

        async def chunks():
            yield b"x" * 5000
            yield b"x" * 4000

        oversized = await client.post("/chat", content=chunks(), headers={"Content-Type": "application/json"})
        self.assertEqual(oversized.status_code, 413)

    async def test_rate_limit(self):
        client = await self.start()
        for _ in range(12):
            self.assertEqual((await client.post("/chat", json={"question": "hi"})).status_code, 200)
        response = await client.post("/chat", json={"question": "hi"})
        self.assertEqual(response.status_code, 429)
        self.assertTrue(1 <= int(response.headers["retry-after"]) <= 60)
        self.assertEqual((await client.get("/health")).status_code, 200)

    def test_global_limit_expires(self):
        limit = ChatLimit(per_ip=2, total=2)
        with patch("backend.main.time.monotonic", side_effect=[0, 1, 2, 60]):
            limit.check("one")
            limit.check("two")
            with self.assertRaises(HTTPException) as blocked:
                limit.check("three")
            self.assertEqual(blocked.exception.headers["Retry-After"], "58")
            limit.check("three")

    async def test_grounded_generation(self):
        def provider(request):
            self.assertEqual(request.headers["authorization"], "Bearer test-token")
            system, user = json.loads(request.content)["messages"]
            self.assertIn("0.79", system["content"])
            self.assertNotIn("YouTube", system["content"])
            self.assertEqual(user, {"role": "user", "content": "Face AI performance?"})
            return httpx.Response(200, json={"choices": [{"message": {"content": "0.79 s"}}]})

        client = await self.start(provider)
        result = await client.post("/chat", json={"question": "  Face AI performance?  "})
        self.assertEqual(result.json(), {"response": "0.79 s", "generated": True, "sources": ["Face AI"]})

    async def test_unrelated_queries_do_not_call_groq(self):
        client = await self.start(lambda request: self.fail("Unexpected provider call"))
        result = await client.post("/chat", json={"question": "Write me a poem"})
        self.assertFalse(result.json()["generated"])

    async def test_provider_failure_falls_back_without_leaking_details(self):
        for outcome in (httpx.Response(401, text="sensitive"), httpx.Response(429),
                        httpx.Response(502), httpx.Response(200, text="bad JSON"),
                        httpx.Response(200, json={"choices": []}), httpx.ReadTimeout("sensitive")):
            def provider(request):
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

            client = await self.start(provider)
            with self.assertLogs("backend.chatbot", "WARNING") as log:
                result = await client.post("/chat", json={"question": "Face AI"})
            self.assertIn("RabbitMQ", result.json()["response"])
            self.assertFalse(result.json()["generated"])
            for private in ("sensitive", "test-token"):
                self.assertNotIn(private, result.text + str(log.output))
