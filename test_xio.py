import asyncio
import json
import unittest

import httpx

from chat import ChatError, local_reply, messages, race, reply
from services import Services


class ChatTests(unittest.IsolatedAsyncioTestCase):
    async def test_fast_failure(self):
        async def fail():
            raise ValueError("private")

        async def success():
            await asyncio.sleep(0.01)
            return "OK"

        self.assertEqual(await race([fail, success]), "OK")

    async def test_empty_and_error(self):
        async def empty():
            return " "

        async def fail():
            raise RuntimeError("private")

        with self.assertRaises(ChatError) as error:
            await race([empty, fail])
        self.assertNotIn("private", str(error.exception))

    async def test_timeout(self):
        with self.assertRaises(ChatError):
            await race([lambda: asyncio.sleep(10)], timeout=0.01)

    async def test_cancel(self):
        started, stopped = asyncio.Event(), asyncio.Event()

        async def slow():
            started.set()
            try:
                await asyncio.sleep(10)
            finally:
                stopped.set()

        task = asyncio.create_task(race([slow]))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stopped.is_set())

    def test_once(self):
        history = [("old", "reply")] * 30
        result = messages(history, "Hallo")
        self.assertEqual(len(result), 22)
        self.assertEqual([m["content"] for m in result].count("Hallo"), 1)
        self.assertEqual(len(history), 30)

    def test_commands(self):
        self.assertIsNone(local_reply("sometimes I wonder"))
        self.assertTrue(local_reply("What time is it?"))
        self.assertEqual(local_reply("My name is Alice"), "Nice to meet you, Alice!")


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_request_shapes_and_fallback(self):
        prompts = []

        async def route(request):
            prompts.append(json.loads(request.content)["messages"])
            if request.url.host == "api.openai.com":
                return httpx.Response(429)
            await asyncio.sleep(0.01)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "yes"}}]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(route)) as client:
            api = Services(client, {"OPENAI_API_KEY": "one", "TOGETHER_API_KEY": "two"})
            self.assertEqual(await reply(api, [], "Hello"), "yes")
            self.assertEqual(prompts, [messages([], "Hello")] * 2)

    async def test_profiles(self):
        store = {}

        def redis(request):
            command, key, *args = json.loads(request.content)
            if command == "SET":
                store[key] = args[0]
                return httpx.Response(200, json={"result": "OK"})
            return httpx.Response(200, json={"result": store.get(key)})

        env = {"UPSTASH_URL": "https://example.test", "UPSTASH_TOKEN": "fake"}
        with self.assertRaises(ValueError):
            Services(None, env)
        async with httpx.AsyncClient(transport=httpx.MockTransport(redis)) as client:
            a, b = [
                Services(client, dict(env, XIO_PROFILE=name))
                for name in ("alice", "bob")
            ]
            await a.save([("old", "old")] + [("q", "a")] * 10)
            self.assertEqual(await b.load(), [])
            self.assertEqual(await a.load(), [["q", "a"]] * 10)

    async def test_local_and_search_without_keys(self):
        api = Services(None, {})
        self.assertTrue(await reply(api, [], "time"))
        with self.assertRaises(ChatError):
            await reply(api, [], "/search weather")
        with self.assertRaises(ChatError):
            await reply(api, [], "hello")
