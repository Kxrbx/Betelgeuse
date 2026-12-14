Betelgeuse (RTX 40xx build)

1. Install Python 3 (python.org) and the NVIDIA driver 551.61 or newer.
2. Double-click start.bat. The first run downloads Qwen4; later runs start the chat at once.

Web server instead of chat: open a terminal here and run
  set BETELGEUSE_BIN=%CD%\bin
  python bin\betelgeuse.py serve qwen4-35b-a3b
