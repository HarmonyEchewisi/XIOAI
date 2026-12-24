import asyncio
import os

from main import AIApp, Services


async def test():
    os.environ.pop("AZURE_SPEECH_KEY", None)
    app = AIApp(Services(None, {}), [])
    task = asyncio.create_task(app.async_run(async_lib="asyncio"))
    await asyncio.sleep(0.5)
    app.input_mode = "text"
    app.setup_input_widgets()
    app.input_widget.text = "My name is Alice"
    app.send_message(None)
    await app.active
    assert app.history == [("My name is Alice", "Nice to meet you, Alice!")]
    app.start_turn("My name is Old")
    app.start_turn("My name is New")
    await app.active
    assert len(app.history) == 2 and app.history[-1][0] == "My name is New"
    app.change_mode(None)
    app.stop()
    await task
    print("UI OK")


asyncio.run(test())
