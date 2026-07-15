@echo off
if not exist data mkdir data
if not exist data\checkpoints mkdir data\checkpoints
start "UDLC" python main_loop.py
start "UDLC Chat" python interactive_chat.py
