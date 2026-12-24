import asyncio
import os

import httpx
from dotenv import load_dotenv
from kivy.app import App
from kivy.clock import Clock
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.scrollview import ScrollView
from kivy.uix.textinput import TextInput

import voice
from chat import LIMIT, ChatError, reply
from services import Services


class AIApp(App):
    def __init__(self, api, history, **kwargs):
        super().__init__(**kwargs)
        self.api = api
        self.history = history
        self.active = None
        self.pending = None
        self.unsaved = False

    def build(self):
        self.input_mode = None  # Will be set by popup
        self.layout = BoxLayout(orientation="vertical")

        # --- Chat history area with scroll ---
        self.scrollview = ScrollView(size_hint=(1, 0.8))
        self.chat_box = BoxLayout(orientation="vertical", size_hint_y=None)
        self.chat_box.bind(minimum_height=self.chat_box.setter("height"))
        self.scrollview.add_widget(self.chat_box)
        self.layout.add_widget(self.scrollview)
        # --- End chat history area ---

        # Placeholder for input widgets
        self.input_widget = None
        self.send_button = None
        self.speak_button = None

        # Add Change Mode button
        self.change_mode_button = Button(text="Change Mode", size_hint=(1, 0.08))
        self.change_mode_button.bind(on_press=self.change_mode)
        self.layout.add_widget(self.change_mode_button)

        self.status = Label(size_hint=(1, 0.07))
        self.layout.add_widget(self.status)
        for question, answer in self.history:
            self.update_chat_history("You: " + question)
            self.update_chat_history("Xio: " + answer)
        Clock.schedule_once(lambda dt: self.show_mode_selection_popup())
        return self.layout

    def show_mode_selection_popup(self):
        """
        Show a popup for the user to choose between text and voice input modes.
        """
        content = GridLayout(cols=1, spacing=10, padding=10)
        text_btn = Button(text="Text with Xio", size_hint=(1, None), height=40)
        voice_btn = Button(text="Speak to Xio", size_hint=(1, None), height=40)
        content.add_widget(text_btn)
        content.add_widget(voice_btn)
        popup = Popup(
            title="Choose Input Mode",
            content=content,
            size_hint=(0.7, 0.4),
            auto_dismiss=False,
        )

        def select_text_mode(instance):
            self.input_mode = "text"
            popup.dismiss()
            self.setup_input_widgets()

        def select_voice_mode(instance):
            self.input_mode = "voice"
            popup.dismiss()
            self.setup_input_widgets()

        text_btn.bind(on_press=select_text_mode)
        voice_btn.bind(on_press=select_voice_mode)
        popup.open()

    def setup_input_widgets(self):
        """
        Set up the input widgets (text or voice) based on the selected mode.
        """
        # Remove old input widgets if any
        if self.input_widget:
            self.layout.remove_widget(self.input_widget)
        if self.send_button:
            self.layout.remove_widget(self.send_button)
        if self.speak_button:
            self.layout.remove_widget(self.speak_button)

        if self.input_mode == "text":
            self.input_widget = TextInput(size_hint=(1, 0.1), multiline=False)
            self.layout.add_widget(self.input_widget)
            self.input_widget.bind(on_text_validate=self.send_message)
            self.send_button = Button(text="Send to Xio", size_hint=(1, 0.1))
            self.send_button.bind(on_press=self.send_message)
            self.layout.add_widget(self.send_button)
        elif self.input_mode == "voice":
            self.speak_button = Button(text="Speak to Xio", size_hint=(1, 0.2))
            self.speak_button.bind(on_press=self.speak_message)
            self.layout.add_widget(self.speak_button)
        # else: do nothing

    def update_chat_history(self, message):
        """
        Add a message to the chat history UI and scroll to the bottom.
        """
        label = Label(text=message, size_hint_y=None, halign="left", valign="top")
        label.bind(
            texture_size=lambda instance, value: setattr(label, "height", value[1])
        )
        label.text_size = (self.scrollview.width * 0.95, None)
        self.chat_box.add_widget(label)
        if len(self.chat_box.children) > 60:
            self.chat_box.remove_widget(self.chat_box.children[-1])

        # Schedule scroll to bottom
        def scroll_to_bottom(dt):
            self.scrollview.scroll_y = 0

        Clock.schedule_once(scroll_to_bottom, 0.1)

    def interrupt(self):
        if self.active:
            self.active.cancel()
            self.active = None
        self.status.text = ""

    def send_message(self, instance):
        text = self.input_widget.text.strip()
        if text:
            self.input_widget.text = ""
            self.start_turn(text)

    def speak_message(self, instance):
        self.start_turn(None)

    def start_turn(self, text):
        self.interrupt()
        self.active = asyncio.create_task(self.converse(text))

    async def persist(self, previous, snapshot):
        try:
            if previous:
                await previous
            await self.api.save(snapshot)
            self.unsaved = False
        except Exception:
            self.unsaved = True
            self.status.text = "History not saved. Will retry on next reply."

    async def converse(self, text):
        try:
            while True:
                if text is None:
                    self.status.text = "Listening..."
                    text = (await asyncio.to_thread(voice.listen)).strip()
                if not text:
                    raise ChatError("No speech detected.")
                if text.lower().rstrip(".!?") == "bye":
                    self.stop()
                    return
                if len(text) > 4000:
                    raise ChatError("Please use 4000 characters or fewer.")
                self.update_chat_history("You: " + text)
                self.status.text = "Thinking..."
                answer = await reply(self.api, self.history, text)
                if self.active is not asyncio.current_task():
                    return
                self.history = (self.history + [(text, answer)])[-LIMIT:]
                self.update_chat_history("Xio: " + answer)
                self.status.text = ""
                # Serialize writes independently of cancellation of speech or UI.
                self.pending = asyncio.create_task(
                    self.persist(self.pending, self.history)
                )
                if self.input_mode != "voice" and not os.getenv("AZURE_SPEECH_KEY"):
                    return
                self.status.text = "Speaking..."
                await voice.speak(answer)
                self.status.text = "History not saved." if self.unsaved else ""
                if self.input_mode != "voice":
                    return
                text = None
        except ChatError as error:
            self.status.text = str(error)
        except Exception:
            self.status.text = (
                "Service unavailable. Check network, audio and API settings."
            )

    def on_stop(self):
        self.interrupt()

    def change_mode(self, instance):
        self.interrupt()
        # Remove input widgets if present
        if self.input_widget:
            self.layout.remove_widget(self.input_widget)
            self.input_widget = None
        if self.send_button:
            self.layout.remove_widget(self.send_button)
            self.send_button = None
        if self.speak_button:
            self.layout.remove_widget(self.speak_button)
            self.speak_button = None
        self.input_mode = None
        self.show_mode_selection_popup()


async def run():
    load_dotenv()
    async with httpx.AsyncClient() as http:
        api = Services(http, os.environ)
        try:
            history = await api.load()
        except Exception:
            raise SystemExit(
                "Cannot load Upstash history. Check settings or disable storage."
            ) from None
        app = AIApp(api, history)
        await app.async_run(async_lib="asyncio")
        if app.pending:
            await app.pending


if __name__ == "__main__":
    asyncio.run(run())
