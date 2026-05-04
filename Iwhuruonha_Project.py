# ============================================================
# IWHURUONHA TEXT TRANSLATOR
# Translates Iwhuruonha (Nigerian South-South Language) ↔ English
# Text-to-Text AI Model with Persistent Memory
# Run with: python iwhuruonha_text.py
# ============================================================

import os # For python to talk to OS
import re # Regular expressions library - used to clean text by removing punctuation so "hello?" and "hello" match the same dictionary entry.
import json # Reads and writes JSON files — used to save and reload the AI conversation history between runs
import requests # Lets Python make web requests — used to send messages to your local Ollama AI and get translations back.
import pandas as pd # A data table library - used to read and write your dictionary CSV file.

# ============================================================
# BASE CLASS
# Handles Ollama AI communication and persistent memory
# ============================================================

class BaseTranslator:

    # Sets up the AI model, server URL, and loads saved conversation history
    def __init__(self, model="llama3"):
        self.model        = model
        self.ollama_url   = "http://localhost:11434/api/chat"
        self.history_path = "data/conversation_history.json"
        self.history      = self._load_history()
        print(f"🧠 Memory loaded: {len(self.history)} previous exchanges")

    # Reads saved conversation history from JSON file so AI remembers past sessions
    def _load_history(self):
        os.makedirs("data", exist_ok=True)
        if os.path.exists(self.history_path):
            with open(self.history_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    # Writes the current conversation history to JSON file after every exchange
    def _save_history(self):
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)

    # Sends a prompt to the local Ollama AI model and returns its reply
    def _ask_ollama(self, prompt):
        self.history.append({"role": "user", "content": prompt})
        try:
            res = requests.post(
                self.ollama_url,
                json={"model": self.model, "messages": self.history, "stream": False},
                timeout=30
            )
            reply = res.json()["message"]["content"].strip()
            self.history.append({"role": "assistant", "content": reply})
            self._save_history()
            return reply
        except:
            return "❌ Could not reach Ollama. Make sure it is running."

    # Removes punctuation and converts text to lowercase for accurate dictionary matching
    def _clean(self, text):
        return re.sub(r'[^\w\s]', '', text.lower().strip())

    # Wipes the conversation history from memory and deletes the saved JSON file
    def clear_history(self):
        self.history = []
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump([], f)
        print("🔄 Conversation history cleared and reset.")

# ============================================================
# DICTIONARY CLASS
# Inherits from BaseTranslator
# Loads, saves, and looks up word pairs from CSV
# ============================================================

class DictionaryManager(BaseTranslator):

    # Calls parent __init__ then loads the dictionary and builds the reverse lookup
    def __init__(self, data_path="data/iwhuruonha_english.csv"):
        super().__init__()
        self.data_path          = data_path
        self.dictionary         = self._load_dictionary()
        self.reverse_dictionary = {v: k for k, v in self.dictionary.items()}
        print(f"📖 Dictionary loaded: {len(self.dictionary)} word pairs")

    # Reads the CSV file and returns a dictionary of Iwhuruonha → English pairs
    def _load_dictionary(self):
        os.makedirs("data", exist_ok=True)
        if not os.path.exists(self.data_path):
            self._create_starter_dictionary()
        df = pd.read_csv(self.data_path)
        return dict(zip(
            df["iwhuruonha"].str.lower().str.strip(),
            df["english"].str.lower().str.strip()
        ))

    # Creates a CSV file with starter Iwhuruonha words if no dictionary exists yet
    def _create_starter_dictionary(self):
        data = {
            "iwhuruonha": [
                "iwhiela", "chibo", "canca", "mini", "wiri", "nne", "nda",
                "owe", "ah-ah", "va pan", "miniwiri", "kini bu renwhianhi",
                "okini e mega", "obu kini e mega", "n'choru nu apirii",
            ],
            "english": [
                "hello", "goodbye", "thank you", "water", "food",
                "mother", "father", "yes", "no", "come here", "soup",
                "what is your name", "how are you",
                "what are you doing", "i want to hear your voice",
            ]
        }
        pd.DataFrame(data).to_csv(self.data_path, index=False)
        print("📄 Starter dictionary created.")

    # Looks up an Iwhuruonha word and returns its English meaning if found
    def lookup(self, text):
        clean = self._clean(text)
        return self.dictionary.get(clean) or self.dictionary.get(text.lower().strip())

    # Looks up an English word and returns its Iwhuruonha equivalent if found
    def reverse_lookup(self, text):
        clean = self._clean(text)
        match = self.reverse_dictionary.get(clean) or self.reverse_dictionary.get(text.lower().strip())
        if not match:
            for iw, en in self.dictionary.items():
                if en == clean:
                    match = iw
                    break
        return match

    # Saves a new word pair to both the in-memory dictionary and the CSV file
    def add_word(self, iwhuruonha_word, english_word):
        iw = iwhuruonha_word.lower().strip()
        en = english_word.lower().strip()
        self.dictionary[iw]         = en
        self.reverse_dictionary[en] = iw
        df = pd.DataFrame({
            "iwhuruonha": list(self.dictionary.keys()),
            "english":    list(self.dictionary.values())
        })
        df.to_csv(self.data_path, index=False)
        print(f"✅ Added: '{iw}' ↔ '{en}'")
        print(f"📖 Dictionary now has {len(self.dictionary)} word pairs")

    # Prints all saved Iwhuruonha and English word pairs to the screen
    def show_dictionary(self):
        print("\n📖 Iwhuruonha Dictionary:")
        print("-" * 40)
        for iw, en in self.dictionary.items():
            print(f"  {iw:<25} → {en}")
        print("-" * 40)

# ============================================================
# MAIN TRANSLATOR CLASS
# Inherits from DictionaryManager (which inherits BaseTranslator)
# Handles translation in both directions with self-teaching
# ============================================================

class IwhuruonhaTranslator(DictionaryManager):

    # Calls parent __init__ then loads tonal words and sets translation direction
    def __init__(self):
        super().__init__()
        self.direction   = "iw_to_en"
        self.tonal_words = self._load_tonal_words()
        self.saved_msg   = "Thank you for teaching me, I will love to learn more!"
        print("🌍 IwhuruonhaTranslator is ready!\n")

    # Reads tonal words from CSV or creates a starter file with "nda" as the first entry
    def _load_tonal_words(self):
        tonal_path = "data/tonal_words.csv"
        tonal = {}
        if os.path.exists(tonal_path):
            df = pd.read_csv(tonal_path)
            for _, row in df.iterrows():
                tonal[row["word"].lower().strip()] = [
                    m.strip() for m in row["meanings"].split("|")
                ]
        else:
            tonal = {"nda": ["father", "how are you"]}
            pd.DataFrame([
                {"word": w, "meanings": "|".join(m)}
                for w, m in tonal.items()
            ]).to_csv(tonal_path, index=False)
            print("📄 Tonal words file created.")
        return tonal

    # Writes all tonal words and their meanings back to the CSV file
    def _save_tonal_words(self):
        pd.DataFrame([
            {"word": w, "meanings": "|".join(m)}
            for w, m in self.tonal_words.items()
        ]).to_csv("data/tonal_words.csv", index=False)

    # Shows numbered meanings for a tonal word and asks the user which one they meant
    def _handle_tonal(self, word):
        meanings = self.tonal_words[word]
        print(f"\n🎵 '{word}' has multiple meanings depending on intonation:")
        for i, m in enumerate(meanings, 1):
            print(f"   [{i}] {m}")
        print(f"   [{len(meanings)+1}] None of these")
        choice = input("   Which meaning did you intend? >>> ").strip()
        try:
            idx = int(choice) - 1
            return meanings[idx] if 0 <= idx < len(meanings) else None
        except:
            return None

    # Replaces known words in a sentence with their translations in brackets as AI clues
    def _partial_translate(self, text, source_dict):
        modified = text
        replacements = []
        for src, tgt in sorted(source_dict.items(), key=lambda x: len(x[0]), reverse=True):
            if src in modified.lower():
                modified = re.sub(re.escape(src), f"[{tgt}]", modified, flags=re.IGNORECASE)
                replacements.append(f"'{src}' = '{tgt}'")
        if replacements:
            print(f"🔍 Recognized: {', '.join(replacements)}")
            print(f"   Partial: {modified}")
        return modified

    # Routes translation to the correct direction based on the current setting
    def translate(self, text):
        if self.direction == "en_to_iw":
            return self._translate_en_to_iw(text)
        return self._translate_iw_to_en(text)

    # Translates Iwhuruonha to English using tonal check, dictionary, then AI fallback
    def _translate_iw_to_en(self, text):
        clean = self._clean(text)

        # Check tonal words first
        if clean in self.tonal_words:
            result = self._handle_tonal(clean)
            if result:
                return f"🎵 {result}"

        # Check dictionary for exact match
        match = self.lookup(text)
        if match:
            return f"📖 {match}"

        # Use partial translation as clues then ask the AI
        partial = self._partial_translate(text, self.dictionary)
        prompt = f"""You are a translator for Iwhuruonha, a Nigerian South-South language.
Some words already translated appear in [brackets].
Use those clues to translate the full sentence to English.
Reply with ONLY the English translation. If unknown reply: UNKNOWN
Input: {partial}"""
        result = self._ask_ollama(prompt)
        if "UNKNOWN" in result.upper() or "❌" in result:
            return self._self_teach(text)
        return f"🤖 {result}"

    # Translates English to Iwhuruonha using reverse dictionary then AI fallback
    def _translate_en_to_iw(self, text):
        # Check reverse dictionary for exact match
        match = self.reverse_lookup(text)
        if match:
            return f"📖 {match}"

        # Use partial translation as clues then ask the AI
        partial = self._partial_translate(text, self.reverse_dictionary)
        prompt = f"""You are a translator for Iwhuruonha, a Nigerian South-South language.
Some words already translated appear in [brackets].
Use those clues to translate the full sentence to Iwhuruonha.
Reply with ONLY the Iwhuruonha translation. If unknown reply: UNKNOWN
Input: {partial}"""
        result = self._ask_ollama(prompt)
        if "UNKNOWN" in result.upper() or "❌" in result:
            return self._self_teach_reverse(text)
        return f"🤖 {result}"

    # Asks the user for the English meaning of an unknown Iwhuruonha word and saves it
    def _self_teach(self, text):
        print(f"\n🤔 I don't know '{text}' yet.")
        print(f"   What does it mean in English? (Press Enter to skip)")
        answer = input("   You: ").strip()
        if not answer:
            return "❓ Unknown — skipped"
        existing = self.dictionary.get(self._clean(text))
        if existing and existing != answer.lower().strip():
            print(f"\n🎵 '{text}' already means '{existing}' — could be tonal!")
            if input("   Save both as tonal meanings? (yes/no) >>> ").strip().lower() == "yes":
                self.add_tonal_word(text, [existing, answer])
                return f"🎵 Saved as tonal: '{existing}' or '{answer}'"
        self.add_word(text, answer)
        print(f"   {self.saved_msg}")
        return f"📖 {answer}"

    # Asks the user for the Iwhuruonha word for an unknown English phrase and saves it
    def _self_teach_reverse(self, text):
        print(f"\n🤔 I don't know how to say '{text}' in Iwhuruonha.")
        print(f"   What is the Iwhuruonha word/phrase? (Press Enter to skip)")
        answer = input("   You: ").strip()
        if not answer:
            return "❓ Unknown - skipped"
        self.add_word(answer, text)
        print(f"   {self.saved_msg}")
        return f"📖 {answer}"

    # Saves a tonal word with multiple meanings to memory and CSV file
    def add_tonal_word(self, word, meanings):
        self.tonal_words[word.lower().strip()] = meanings
        self._save_tonal_words()
        print(f"🎵 Tonal word saved: '{word}' → {meanings}")

    # Prints all tonal words and their possible meanings to the screen
    def show_tonal_words(self):
        print("\n🎵 Tonal Words:")
        print("-" * 40)
        for word, meanings in self.tonal_words.items():
            print(f"  {word:<20} → {' | '.join(meanings)}")
        print("-" * 40)

    # Shows a summary of how much the AI has learned so far across all categories
    def show_memory_stats(self):
        print("\n🧠 Memory Stats:")
        print("-" * 40)
        print(f"  Dictionary words    : {len(self.dictionary)}")
        print(f"  Tonal words         : {len(self.tonal_words)}")
        print(f"  Conversation history: {len(self.history)} exchanges")
        print("-" * 40)

# ============================================================
# MAIN — Run the program
# ============================================================

def main():
    ai = IwhuruonhaTranslator()

    # == Customize these with real Iwhuruonha words ===========
    GREETING_IW      = "Iwhiela! Kini ichoru jukwuama?"      # [Iwhuruonha → English prompt]
    GREETING_EN      = "Hello! What do you want to ask me?"  # [English → Iwhuruonha prompt]
    GOODBYE          = "Chibo! 👋"                            # [Display when quitting]
    # UNKNOWN          = "Nnunai ha ikuru"                      # [Printed when the microphone doesn't catch what was said]
    # PLEASE_TRY_AGAIN = "Biko meshi han"                       # [Printed after UNKNOWN to tell you to speak again]
    SAVED_MSG        = "Nnunai! Mme chepan"                   # [Printed when the AI learns and saves a new word]
    # =========================================================

    print("=" * 50)
    print("   IWHURUONHA TEXT TRANSLATOR")
    print("   Nigerian South-South Language ↔ English")
    print("=" * 50)
    print("  type anything  → translate it")
    print("  'flip'         → switch language direction")
    print("  'add'          → add a new word (saves both ways)")
    #print("  'tonal'        → add a tonal word")
    print("  'words'        → show full dictionary")
    #print("  'tones'        → show tonal words")
    print("  'memory'       → show memory stats")
    print("  'clear_history'      → clear conversation history")
    print("  'quit'         → exit")
    print("=" * 50)

    while True:
        if ai.direction == "iw_to_en":
            direction_label  = "Iwhuruonha → English"
            current_greeting = GREETING_IW
        else:
            direction_label  = "English → Iwhuruonha"
            current_greeting = GREETING_EN

        print(f"\n[{direction_label}] {current_greeting}")
        user_input = input(">>> ").strip()

        if not user_input:
            continue

        elif user_input.lower() == "quit":
            print(f"\n{GOODBYE}")
            break

        elif user_input.lower() == "flip":
            ai.direction = "en_to_iw" if ai.direction == "iw_to_en" else "iw_to_en"
            label = "English → Iwhuruonha" if ai.direction == "en_to_iw" else "Iwhuruonha → English"
            print(f"🔄 Direction switched to: {label}")

        elif user_input.lower() == "add":
            iw = input("   Iwhuruonha word/phrase: ").strip()
            en = input("   English translation:    ").strip()
            ai.add_word(iw, en)

        elif user_input.lower() == "tonal":
            word = input("   Iwhuruonha word: ").strip()
            print("   Enter each English meaning one by one.")
            print("   Press Enter on an empty line when done.")
            meanings = []
            while True:
                m = input(f"   Meaning {len(meanings)+1}: ").strip()
                if not m:
                    break
                meanings.append(m)
            if meanings:
                ai.add_tonal_word(word, meanings)

        elif user_input.lower() == "words":
            ai.show_dictionary()

        elif user_input.lower() == "tones":
            ai.show_tonal_words()

        elif user_input.lower() == "memory":
            ai.show_memory_stats()

        elif user_input.lower() == "history":
            ai.clear_history()

        else:
            result = ai.translate(user_input)
            label  = "Iwhuruonha" if ai.direction == "en_to_iw" else "English"
            print(f"✅ {label}: {result}")

if __name__ == "__main__":
    main()
    