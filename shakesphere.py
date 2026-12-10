"""Local Shakesphere desktop app. Start with ~/qwen-env/bin/python shakesphere.py."""
import json
import os
import platform
from pathlib import Path
import sys

APP = Path(__file__).resolve()

def serve():
    import torch
    from v2 import GPTLanguageModel, device

    model = None
    for line in sys.stdin:
        try:
            count = int(line)
            if count < 1:
                raise ValueError("Enter a positive whole number.")
            if model is None:
                checkpoint = torch.load(APP.with_name("minigpt.pt"), map_location="cpu",
                                        weights_only=True)
                chars = checkpoint["chars"]
                candidate = GPTLanguageModel(**checkpoint["config"])
                candidate.load_state_dict(checkpoint["model_state_dict"])
                context = torch.tensor([[chars.index("\n")]], device=device)
                model = candidate.to(device).eval()
            with torch.inference_mode():
                tokens = model.generate(context, max_new_tokens=count)
            reply = {"text": "".join(chars[i] for i in tokens[0, 1:].tolist())}
        except Exception as exc:
            reply = {"error": str(exc)}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        serve()
    else:
        major = platform.mac_ver()[0].split(".")[0]
        sdk = Path(f"/Library/Developer/CommandLineTools/SDKs/MacOSX{major}.sdk")
        arguments = ["-sdk", str(sdk)] if sdk.is_dir() else []
        os.execv("/usr/bin/swift", ["swift", *arguments, str(APP.with_name("Window.swift")),
                                    sys.executable, str(APP)])
