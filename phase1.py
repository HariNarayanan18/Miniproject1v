# phase1_tool.py
# Interactive Toxicity Detection Tool

import argparse
import pandas as pd
from transformers import pipeline
import torch

# For colored terminal text
try:
    from colorama import init, Fore, Style
    init(autoreset=True)
except ImportError:
    print("Colorama not found. Install it with: pip install colorama")
    Fore = Style = type('', (), {})()  # dummy if colorama missing
    Fore.RED = Fore.GREEN = Fore.CYAN = ""
    Style.BRIGHT = Style.RESET_ALL = ""

def get_device_arg():
    return 0 if torch.cuda.is_available() else -1

def load_classifier():
    device = get_device_arg()
    print(Fore.CYAN + f"🔹 Using {'GPU (cuda)' if device == 0 else 'CPU'} for inference...")
    classifier = pipeline("text-classification", model="unitary/toxic-bert", device=device)
    return classifier

def interactive_mode(classifier):
    print(Fore.CYAN + Style.BRIGHT + "\n=== TOXICITY DETECTOR ===")
    print(Fore.CYAN + "Type a sentence to check if it’s toxic or non-toxic.")
    print("Type 'exit' or 'quit' to stop.\n" + "-"*50)

    while True:
        try:
            text = input(Fore.CYAN + "Enter comment: ").strip()
        except (KeyboardInterrupt, EOFError):
            print(Fore.CYAN + "\nExiting.")
            break

        if not text:
            continue
        if text.lower() in ("exit", "quit"):
            print(Fore.CYAN + "Goodbye.")
            break

        try:
            res = classifier(text)[0]
            label = res['label']
            score = res['score']

            if label.upper() == "TOXIC":
                print(Fore.RED + f"Prediction: {label} | Confidence: {score:.4f}")
            else:
                print(Fore.GREEN + f"Prediction: {label} | Confidence: {score:.4f}")

            print("-"*50)

        except Exception as e:
            print(Fore.RED + "Error during classification:", e)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["interactive"], default="interactive")
    args = parser.parse_args()

    clf = load_classifier()

    if args.mode == "interactive":
        interactive_mode(clf)

if __name__ == "__main__":
    main()
