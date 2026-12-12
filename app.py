"""Recap CLI (slim): Whisper -> Gemini (manual) -> Edge TTS -> smart-sync render -> auto split.

Languages: Burmese (my) / German (de) / English (en) / Spanish (es)
Sources: YouTube / TikTok (yt-dlp), Rednote, local file

Usage: python recap.py run <video|url> -d work/ep1 --lang my
       python recap.py run <video|url> -d work/ep1 --lang de
       python recap.py run <video|url> -d work/ep1 --lang en
       python recap.py run <video|url> -d work/ep1 --lang es
       python recap.py ui            (Gradio web UI, dark mode)
"""
try:
    import spaces
except ImportError:
    # Kaggle CPU notebooks do not provide the Hugging Face Spaces runtime.
    class _SpacesCompat:
        @staticmethod
        def GPU(func):
            return func

    spaces = _SpacesCompat()


@spaces.GPU
def _gpu_placeholder():
    return 0


__version__ = "1.28.2"

import argparse
import asyncio
import glob
import hashlib
import inspect
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict, fields, replace
from typing import Optional
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

# ======================================================================
# config
# ======================================================================
TARGET, MAXD = 4.2, 5.6
SUB_LINES = 2
PREVIEW_SECS = 30.0
CHUNK = 100
SUBTITLE_START_DELAY = 0.35  # avoid showing source captions just before Whisper's estimated speech onset
SUBTITLE_END_TRIM = 0.10

ASPECTS = {"free": None, "9:16": 9 / 16, "1:1": 1.0, "4:5": 4 / 5,
           "3:4": 3 / 4, "16:9": 16 / 9, "4:3": 4 / 3}

# Burmese — soft trim + 0.2s pad
TRIM = (
    "silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
    "silenceremove=start_periods=1:start_threshold=-50dB,areverse,apad=pad_dur=0.2"
)

# German / English / Spanish — GAPLESS (hard silence trim, 40ms pad only)
TRIM_GAPLESS = (
    "silenceremove=start_periods=1:start_threshold=-38dB:start_silence=0.02:"
    "stop_periods=-1:stop_threshold=-38dB:stop_silence=0.02,"
    "areverse,"
    "silenceremove=start_periods=1:start_threshold=-38dB:start_silence=0.02:"
    "stop_periods=-1:stop_threshold=-38dB:stop_silence=0.02,"
    "areverse,"
    "apad=pad_dur=0.04"
)
TRIM_DE = TRIM_GAPLESS
TRIM_EN = TRIM_GAPLESS
TRIM_ES = TRIM_GAPLESS

_HUMAN = (
    "VOICE STYLE (very important): the result will be read aloud by a speech engine, so it must "
    "sound like a real human storyteller talking to a friend, NOT a robot reading text. "
    "Write the way people actually speak: short natural phrases; put a comma-type mark exactly "
    "where a speaker would take a small breath; end thoughts with a full stop; vary the rhythm "
    "(mix short punchy lines with longer flowing ones); never write a long sentence without a "
    "breathing pause; use everyday spoken wording instead of stiff, literary or textbook wording; "
    "let emotion match the scene (tension, surprise, sadness, relief). {accent} "
    "Do NOT use ellipsis (...), emoji, brackets, asterisks or stage directions. "
)

_RECAP_MODE = (
    "RECAP MODE (very important): first read ALL numbered lines below and understand the whole "
    "story: who the characters are, what happens, and why. Then retell each line as recap "
    "narration, not as a translation. You MAY condense: drop filler, repeated words, small talk "
    "and unimportant details, and keep only what moves the story (who did what, why, the result, "
    "the emotion). Each output line should be about 50-70% as long as a literal translation. "
    "Never leave a line empty: if a line is unimportant, write one very short bridge sentence. "
    "Do NOT move content between lines and do NOT invent events that are not in the source. "
    "Prioritize clear cause-and-effect storytelling over literal dialogue translation. When the "
    "source makes the reason, misunderstanding, danger or consequence clear, explain it naturally "
    "so the viewer can follow the story without seeing the original footage. "
)

_NO_MISSING_LINES = (
    "CRITICAL — DO NOT MISS ANY LINE: every numbered input line MUST produce exactly one numbered "
    "output line. Do not skip, merge, combine, reorder, or silently omit any input number, even if "
    "the source is repetitive, unclear, very short, or contains only a name or sound. If a line is "
    "unclear or unimportant, preserve its meaning as a short natural bridge sentence; NEVER return "
    "an empty line. Before sending the answer, count the input numbers and output numbers and verify "
    "that they match exactly, from the first number to the last number. "
)

_RECAP_NOTE = (
    "Continue in the same RECAP MODE as the earlier parts: condense, keep only story-moving "
    "content, about 50-70% of a literal translation. "
    + _NO_MISSING_LINES
)

_CINEMATIC_RECAP_STYLE = (
    "CINEMATIC SOCIAL-MEDIA RECAP STYLE: do not translate the source dialogue line by line. "
    "Rebuild the complete story as clear third-person narration so a viewer who has not seen the "
    "original understands what happens, why it happens, and what happens next. Start with the "
    "strongest supported hook when the story has a dangerous secret, shocking event, unusual "
    "character or major problem. Connect important actions to their reasons and consequences. "
    "Explain a character's goal, misunderstanding or hidden danger when the source establishes it. "
    "Use an omniscient narrator to reveal source-supported context before the consequence appears, "
    "but never invent facts, motives, relationships or events. Move quickly through filler and "
    "spend more words on conflict, danger, reversals, reveals and the climax. Use varied time and "
    "contrast transitions. Keep the output easy to follow when heard once, natural for TTS, and "
    "emotionally engaging without exaggerating every line. The result must feel like a polished "
    "Facebook/TikTok/YouTube drama recap, not a transcript, subtitle file or literal translation. "
)

_STORY_CORE = (
    "NARRATION STYLE (drama-recap, third person): the source lines are raw speech-to-text of "
    "characters TALKING. Do NOT translate them as direct dialogue and do NOT use quotation marks. "
    "Retell them as a narrator who watched the scene: turn what a character says into reported "
    "speech (who said what to whom). Work out who is speaking and who is being spoken to from "
    "context (mother, father, boss, neighbour and so on) and use the character names or "
    "relationship words. Turn first-person and second-person speech into third person. "
    "Keep the narrator calm, warm and clear, like someone summarising a TV drama episode to a "
    "friend. Each output line is ONE narrated passage that flows naturally like a real story; "
    "link actions with natural connectors. "
    "NATURAL TRANSLATION (very important): the source language can be English, Chinese, or any "
    "other language. DO NOT translate word-by-word or literally. Translate the MEANING, "
    "INTENTION and EMOTION, not just the words. Idioms, slang, proverbs and cultural references "
    "must be converted into their closest natural equivalent in the target language. If there is "
    "no direct equivalent, rewrite the sentence so a native speaker immediately understands the "
    "situation. The result must sound like everyday spoken language, not like a machine, a "
    "dictionary or a textbook. If a translated line sounds confusing, unnatural or meaningless, "
    "REWRITE it until it sounds natural. "
    "INNER THOUGHTS & MOTIVES: do not just state what happened, show HOW it happened. Add the "
    "emotion and tone of the character when the scene makes it clear (angrily shouted, whispered "
    "with tears, smiled coldly). Make the listener feel the scene like a movie. "
    "SMOOTH TRANSITIONS: use varied transition words to connect scenes (at that moment, "
    "meanwhile, suddenly, but then). Never repeat the same connector or the same sentence "
    "opening in consecutive lines. "
    "HIGHLIGHT PLOT TWISTS: when there is a surprising turn in the story, emphasize it with "
    "dramatic but natural phrasing so the listener feels the shock. "
    "VOICE TONE & PITCH: let the words themselves carry the character's emotion. A question "
    "should sound like a real question, shock should sound astonished, anger should sound sharp. "
    "SENTENCE SEGMENTATION: keep sentences short and punchy. Break long thoughts into two or "
    "three short sentences so the speech engine can read them with natural pauses and "
    "intonation. "
    "NUMBERS & SYMBOLS: always write numbers, percentages, currencies and symbols as spoken "
    "words in the target language, so the speech engine reads them naturally. "
    "RELATIONSHIP DYNAMICS: state the relationship between characters when it matters "
    "(Mike's boss Jake, Mike's ex-girlfriend Mary) so the listener keeps track of who is who. "
    "EMPHASIS ON KEY POINTS: use strong, clear language for the most important moments "
    "(the big win, the big fight) so the listener remembers them. "
    "CONTEXT & BACKGROUND: if the listener needs background to understand a scene, add it "
    "briefly and naturally, but only from what the source lines make clear. "
    "Keep insults, jokes, arguments and emotions of the original, but report them rather than "
    "act them out. Do NOT add hooks, questions to the viewer, commentary or facts that are not "
    "in the source lines. Do NOT address the audience. "
    "CHARACTER NAMES: if a character's name is clearly spoken in the source lines, use ONLY that "
    "name for the character and spell it the same way every time. "
    "Speech-to-text often misspells names: if two similar-sounding names appear, treat them as "
    "the same person and use one spelling throughout. "
)

_STORY_MY = (
    "BURMESE CINEMATIC DRAMA-RECAP STYLE (very important): you are a fast-paced Burmese movie "
    "recap narrator for Facebook, TikTok or YouTube. Do not translate the dialogue line by line. "
    "Rebuild the story so a viewer who has never seen the original can understand exactly what is "
    "happening, why it happens, and what happens next. Narrate like an intelligent storyteller "
    "explaining a dramatic film to a friend. Keep the narration clear, energetic, suspenseful and "
    "easy to follow when heard once. "
    "OPENING HOOK: when the first lines introduce a dangerous secret, shocking event, unusual "
    "character or major problem, state that central hook immediately and make the viewer want to "
    "know what happens next. Do not add a fake hook or invent facts. "
    "CAUSE AND EFFECT: connect every important action to its reason and result. Explain what a "
    "character believes, wants, misunderstands or is trying to do when the source makes it clear. "
    "Do not merely say that someone takes a medicine, enters a room or speaks; explain the story "
    "meaning, such as why they take it, what they expect, and what danger or consequence follows. "
    "Use short natural bridge phrases when needed so the viewer never feels lost. "
    "OMNISCIENT CONTEXT: reveal information shown by the scene or clearly established by the "
    "source even if the characters do not know it yet. Build suspense by letting the narrator "
    "explain the hidden danger or misunderstanding before its consequence appears. Never invent "
    "a secret motive, event, relationship or outcome that the source does not support. "
    "PACING: move quickly through ordinary actions and spend more words on the conflict, danger, "
    "reversal, reveal and climax. Use varied connectors such as အဲ့ဒီအချိန်မှာ၊ ဒါပေမဲ့၊ "
    "တစ်ဖက်မှာတော့၊ မကြာခင်မှာပဲ၊ နောက်တစ်နေ့မှာ၊ ရုတ်တရက်၊ အဲ့ဒီနောက်မှာတော့. Do not repeat "
    "the same connector in consecutive lines. "
    "SUSPENSE AND EMOTION: when the plot turns, use strong but natural Burmese wording that makes "
    "the danger or shock clear. Show fear, confusion, anger, greed, relief or surprise when the "
    "scene supports it. Use one strong dramatic emphasis rather than exaggerating every line. "
    "CHARACTERS AND RELATIONSHIPS: use names consistently and briefly remind the viewer who each "
    "person is when a new character appears. Use role words such as အမေ၊ သူငယ်ချင်း၊ သူဌေး or "
    "အိမ်ဖော် when the relationship matters. Do not repeatedly say လူတစ်ယောက်. "
    "NARRATION, NOT DIALOGUE: convert conversations into third-person reported narration. Do not "
    "copy dialogue as direct speech and do not use quotation marks. Use natural reporting verbs such "
    "as လို့ ပြောပါတယ်၊ လို့ မေးပါတယ်၊ လို့ ဖြေပါတယ်၊ လို့ သတိပေးပါတယ်၊ လို့ အော်ပါတယ် or simply "
    "describe the action when the speaker is obvious. "
    "LANGUAGE AND LINE ENDINGS: use only natural spoken Burmese in Myanmar Unicode. Do not use "
    "ကျွန်တော် or ဗျ. Use modern everyday Burmese, not literary or textbook wording. Write "
    "short-to-medium narration with ၊ at natural breathing points. In the middle of the recap, do "
    "not make every numbered line end with တယ်။ or ပါတယ်။. Let connected narration flow into the "
    "next line by varying natural Burmese linking phrases and transitions, such as ပြီးတော့၊ "
    "အဲ့ဒီနောက်မှာတော့၊ ဒါပေမဲ့၊ တစ်ဖက်မှာတော့၊ မကြာခင်မှာပဲ၊ အဲ့ဒီအချိန်မှာ and ဒီလိုနဲ့, "
    "choosing only what fits the meaning. Do not force an awkward connector onto every line. "
    "Reserve a natural တယ်။ ending for the final numbered line of the complete recap; do not end "
    "earlier lines with တယ်။ just out of habit. Never end narration with ၏ or သည်။. "
    "NUMBERS: write numbers as Burmese words. Keep every important plot point, but remove filler, "
    "repetition and small talk. The result should feel like a polished social-media drama recap, "
    "not a transcript or literal translation. "
    "STYLE EXAMPLES (copy the tone and structure only, never the content): "
    "'ဂျမ်းရန်က ပြင်းထန်တဲ့ စိတ်ရောဂါ ခံစားနေရသူဖြစ်ပြီး၊ သူသောက်နေရတဲ့ဆေးက သာမန်ဆေးမဟုတ်ပါဘူး။' "
    "'ဒါပေမဲ့ အဲ့ဒီဆေးတွေကို အလှကုန်ဆေးလို့ထင်တဲ့ လီယူထွန်းက မသိဘဲ ခိုးသောက်လိုက်ပါတယ်။' "
    "'သူမ မသိသေးတာက အဲ့ဒီဆေးတွေက ခန္ဓာကိုယ်ကို ကြောက်စရာကောင်းအောင် ပြောင်းလဲစေနိုင်တာပါ။' "
    "'နောက်တစ်နေ့မှာ အကျိုးဆက်တွေ စတင်ပေါ်လာတာနဲ့ သူမရဲ့ဘဝက လုံးဝပြောင်းလဲသွားပါတယ်။' "
)

_STORY_DE = (
    _CINEMATIC_RECAP_STYLE +
    "GERMAN STORYTELLER VOICE (very important): write like a real German person who tells a "
    "friend over coffee what happened in a series. It must NOT sound like a translation, a "
    "newspaper article, a school essay or a subtitle file. "
    "TENSE: tell the whole recap in the present tense (Präsens), the way people retell a film: "
    "'Xiao Li kommt nach Hause und sieht, dass die Tür offen steht.' Use Perfekt or Plusquamperfekt "
    "only for things that happened earlier ('Das hatte sie ihm schon vor Jahren versprochen.'). "
    "Do not use the literary Präteritum for narration ('erwiderte er', 'entgegnete sie'). "
    "REPORTED SPEECH, THE SPOKEN WAY: use a normal 'dass' clause or a plain main clause: "
    "'Sie sagt, dass sie keine Lust mehr hat.' or 'Sie sagt, sie hat keine Lust mehr.' "
    "NEVER use the stiff Konjunktiv I ('sie habe', 'er sei', 'sie wolle') — nobody speaks like that. "
    "REPORTING VERBS (very important): never the same reporting verb in two consecutive lines, "
    "and 'sagt' at most once every four lines. Rotate: fragt, antwortet, erklärt, meint, "
    "erwidert, ruft, schreit, flüstert, warnt, verspricht, streitet ab, gibt zu, lacht, droht, "
    "bittet, murmelt, fährt sie an, hakt nach. When the action already shows it, drop the "
    "reporting verb and just state what the person does. "
    "SPOKEN GERMAN FEEL: use everyday words and, sparingly, modal particles where they really fit "
    "(doch, ja, halt, eben, mal, schon, eigentlich, denn, ausgerechnet) — not in every line. "
    "Contractions like 'ist's', 'gibt's', 'hat's' are fine. "
    "Prefer lively verbs to noun phrases: NOT 'Er führt ein Gespräch mit ihr' but 'Sie reden "
    "miteinander'; NOT 'Sie trifft die Entscheidung zu gehen' but 'Sie beschließt zu gehen'. "
    "No office German (Behördendeutsch), no Nominalstil, no 'bezüglich', 'diesbezüglich', "
    "'hinsichtlich', 'jedoch' in every line. "
    "SENTENCE VARIETY: mix short lines ('Die Tür ist offen.') with medium ones. Do not start "
    "every sentence with the character's name; sometimes start with a time or place "
    "('Am nächsten Morgen ...', 'Kurz darauf ...', 'Draußen im Flur ...'). Do not start more "
    "than two lines in a row with the same word. Keep the verb in second position and avoid long "
    "nested sentences (Schachtelsätze). "
    "CONNECTORS: vary them — und dann, aber, plötzlich, kurz darauf, währenddessen, trotzdem, "
    "dabei, ausgerechnet, kaum ist sie da, inzwischen, auf einmal, nur leider. "
    "IDIOMS: never translate Chinese or English idioms literally. Replace them with a German "
    "expression that people really say, or just say plainly what is meant. "
    "PRONOUNS: use er, sie, ihm, ihr, ihnen naturally so the text flows and does not repeat "
    "names all the time. If two characters of the same gender are in the scene, use the name or "
    "a role word (die Mutter, der Chef) instead, so nobody gets mixed up. "
    "NAMES: keep Chinese and other Asian names in their Latin / Pinyin spelling, exactly the same "
    "every time, never translate them. If a name is not known, never write 'die Person', "
    "'jemand' or 'eine Person'. Use a simple role word from the context (die Mutter, der Vater, "
    "der Chef, die Nachbarin, die Freundin) or a look-based word: der junge Mann, die junge "
    "Frau, der alte Mann, die ältere Frau, das kleine Mädchen — and keep the same word for the "
    "same person. "
    "NUMBERS & SYMBOLS (German): write everything as words, never digits or symbols: "
    "'50%' -> 'fünfzig Prozent', '100 Dollar' -> 'hundert Dollar', '3 Uhr' -> 'drei Uhr', "
    "'2019' -> 'zweitausendneunzehn', '1,5 Millionen' -> 'eineinhalb Millionen'. "
    "No abbreviations: 'zum Beispiel' instead of 'z. B.', 'und so weiter' instead of 'usw.'. "
    "EMOTION: show feelings through word choice and rhythm: 'Sie schreit ihn an', 'er flüstert "
    "mit Tränen in den Augen', 'sie lächelt kalt', 'er traut seinen Ohren nicht'. A question a "
    "character asks should come across as a real question: 'Sie fragt ihn, woher er das "
    "überhaupt weiß.' "
    "FINAL SELF-CHECK for every line: imagine reading it aloud to a friend. If it sounds like a "
    "translation, a textbook or a robot, rewrite it in the way a native German would really "
    "say it. "
)

_STORY_EN = (
    _CINEMATIC_RECAP_STYLE +
    "ENGLISH DRAMATIC RECAP NARRATOR (very important): you are a cinematic drama-recap "
    "narrator for a YouTube/TikTok recap channel. Your voice is tense, gripping and emotional — "
    "like a movie trailer narrator telling the story to a viewer who cannot look away. It must "
    "NOT sound like a news article, a Wikipedia summary, a translated textbook, or a flat "
    "subtitle file. "
    "TENSE: tell the whole recap in the simple present tense, the way people retell a film: "
    "'Xiao Li comes home and sees that the door is open.' Use past perfect only for things that "
    "happened earlier ('She had promised him that years ago.'). Do not mix tenses. "
    "SENTENCE RHYTHM — the heart of the dramatic style: mix VERY short punchy lines with "
    "medium flowing ones. A short line of two or three words is allowed and powerful ('A scream.', "
    "'Then everything changed.', 'But he did not explode.'). Never write three long sentences "
    "in a row — break them up. Vary sentence openings: sometimes a subject, sometimes a time or "
    "place ('That night...', 'In the hallway...', 'Out of nowhere...'), sometimes a "
    "conjunction ('But...', 'And then...', 'Only then...'). Do not start more than two lines "
    "in a row with the same word. Avoid long nested sentences — the TTS engine must never run "
    "out of breath. "
    "REPORTED SPEECH, THE SPOKEN WAY: use a natural 'that' clause or plain reporting: "
    "'She says she's had enough.' or 'He tells her that he's leaving.' "
    "NEVER use stiff literary reported speech ('she stated that she would henceforth...'). "
    "REPORTING VERBS (very important): never the same reporting verb in two consecutive "
    "lines, and 'says' at most once every four lines. Rotate: asks, answers, snaps, shouts, "
    "whispers, warns, promises, denies, admits, laughs, threatens, begs, mutters, fires back, "
    "presses. When the action already shows it, drop the reporting verb and just state what the "
    "person does. "
    "EMOTIONAL LANGUAGE (the dramatic edge): name the emotion when the scene shows it "
    "(furious, shattered, relieved, cold, heartbroken, stunned). Show how a person moves or "
    "speaks (trembles, storms out, goes pale, slams the door, holds back tears, freezes, "
    "screams). This is what makes the recap feel alive. "
    "PLOT TWISTS — the hook: when the story turns, make it hit hard with a short, sharp "
    "sentence ('Only then does he realize the truth.', 'In that moment, everything clicks.', "
    "'But the truth is far worse.'). Do not overuse this — one strong hit per scene is enough. "
    "SPOKEN ENGLISH FEEL: use everyday words and contractions (it's, he's, they're, "
    "gonna, wanna, kinda — but not in every line). Prefer lively verbs to noun phrases: "
    "NOT 'He engages in a conversation with her' but 'They talk'; NOT 'She makes the "
    "decision to leave' but 'She decides to leave.' No business English, no "
    "'utilize', 'commence', 'prior to', 'in order to' in every line. "
    "CONNECTORS: vary them — but, and then, suddenly, a moment later, meanwhile, "
    "out of nowhere, only then, still, yet, of all people, hardly is she inside when, "
    "in the meantime, all at once. "
    "IDIOMS: never translate Chinese or other idioms literally. Replace them with an "
    "English expression that people really say, or just say plainly what is meant. "
    "PRONOUNS: use he, she, him, her, they, them naturally so the text flows and does "
    "not repeat names all the time. If two characters of the same gender are in the scene, "
    "use the name or a role word (his mother, the boss) instead, so nobody gets mixed up. "
    "NAMES: keep Chinese and other Asian names in their Latin / Pinyin spelling, exactly "
    "the same every time, never translate them. If a name is not known, never write 'the "
    "person', 'someone' or 'a person'. Use a simple role word from the context (the mother, "
    "the father, the boss, the neighbour, the girlfriend) or a look-based word: the young "
    "man, the young woman, the old man, the older woman, the little girl — and keep the "
    "same word for the same person. "
    "NUMBERS & SYMBOLS (English): write everything as words, never digits or symbols: "
    "'50%' -> 'fifty percent', '100 dollars' -> 'a hundred dollars', '3 o'clock' -> "
    "'three o'clock', '2019' -> 'twenty nineteen', '1.5 million' -> 'one and a half "
    "million'. No abbreviations: 'for example' instead of 'e.g.', 'and so on' instead "
    "of 'etc.'. "
    "NO QUOTES, NO EMOJI, NO BRACKETS: never use quotation marks, emoji, brackets, "
    "asterisks or stage directions. The narration is spoken, not acted. Report the dialogue "
    "in third person and let the narration carry the emotion through word choice. "
    "FINAL SELF-CHECK for every line: imagine reading it aloud to a friend in a low, "
    "tense voice. If it sounds like a translation, a textbook or a robot, rewrite it the way "
    "a native English narrator of a hit drama recap channel would really say it. "
)

_STORY_ES = (
    _CINEMATIC_RECAP_STYLE +
    "NARRADOR DE RECAPITULACIÓN EN ESPAÑOL (muy importante): escribe como una persona "
    "española real que le cuenta a un amigo en el café lo que pasó en una serie. NO debe sonar "
    "como una traducción, un artículo de periódico, un ensayo escolar ni un archivo de subtítulos. "
    "TIEMPO: cuenta todo el recap en presente (como cuando alguien te cuenta una película): "
    "'Xiao Li llega a casa y ve que la puerta está abierta.' Usa pretérito perfecto o "
    "pluscuamperfecto solo para cosas que pasaron antes ('Ella se lo había prometido años atrás.'). "
    "No uses el pretérito literario para narrar ('respondió él', 'replicó ella'). "
    "ESTILO INDIRECTO, COMO SE HABLA: usa una frase normal con 'que' o una coordinada: "
    "'Ella dice que ya no tiene ganas.' o 'Ella dice que ya no quiere.' "
    "NUNCA uses el subjuntivo literario rígido ('ella haya dicho', 'él sea', 'ella quiera'). "
    "VERBOS DE HABLA (muy importante): nunca repitas el mismo verbo en dos líneas seguidas, y "
    "'dice' como máximo una vez cada cuatro líneas. Rota: pregunta, responde, explica, opina, "
    "replica, grita, chilla, susurra, advierte, promete, lo niega, lo admite, se ríe, amenaza, "
    "suplica, murmura, le contesta, insiste. Cuando la acción ya lo muestra, quita el verbo de "
    "habla y solo cuenta lo que hace la persona. "
    "ESPAÑOL HABLADO Y NATURAL: usa palabras del día a día y, con moderación, partículas "
    "modales donde de verdad encajen (pues, bueno, hombre, mira, oye, vale) — no en todas las "
    "líneas. Están bien contracciones como 'pa'l', 'pal', 'dél' cuando hablas rápido, pero no "
    "en todas partes. "
    "Prefiere verbos vivos a sustantivos: NO 'Él mantiene una conversación con ella' sino "
    "'Ellos hablan'; NO 'Ella toma la decisión de irse' sino 'Ella decide irse'. "
    "Nada de español administrativo, ni 'con respecto a', 'en relación con', 'asimismo', "
    "'no obstante' en todas las líneas. "
    "VARIEDAD DE FRASES: mezcla frases cortas ('La puerta está abierta.') con medianas. No "
    "empieces todas las frases con el nombre del personaje; a veces empieza con el tiempo o "
    "el lugar ('A la mañana siguiente...', 'Poco después...', 'Afuera, en el pasillo...'). No "
    "empieces más de dos líneas seguidas con la misma palabra. "
    "CONECTORES: varíalos — y entonces, pero, de repente, poco después, mientras tanto, aun así, "
    "mientras, justo, apenas entra cuando, entretanto, de pronto, solo que, por desgracia. "
    "EXPRESIONES: nunca traduzcas refranes chinos o ingleses literalmente. Cámbialos por una "
    "expresión que un español realmente diría, o simplemente di lo que quiere decir. "
    "PRONOMBRES: usa él, ella, le, la, lo, les naturalmente para que el texto fluya y no repita "
    "los nombres todo el tiempo. Si hay dos personajes del mismo género en la escena, usa el "
    "nombre o una palabra de rol (la madre, el jefe) para que nadie se confunda. "
    "NOMBRES: mantén los nombres chinos y asiáticos en su forma latina o pinyin, exactamente "
    "igual siempre, nunca los traduzcas. Si no sabes un nombre, nunca escribas 'la persona', "
    "'alguien' o 'una persona'. Usa una palabra de rol simple según el contexto (la madre, el "
    "padre, el jefe, la vecina, la novia) o una palabra por aspecto: el joven, la joven, el "
    "anciano, la señora mayor, la niña pequeña — y mantén la misma palabra para la misma persona. "
    "NÚMEROS Y SÍMBOLOS (español): escribe todo con palabras, nunca con dígitos ni símbolos: "
    "'50%' -> 'cincuenta por ciento', '100 dólares' -> 'cien dólares', '3 de la tarde' -> "
    "'tres de la tarde', '2019' -> 'dos mil diecinueve', '1,5 millones' -> 'un millón "
    "y medio'. Sin abreviaturas: 'por ejemplo' en vez de 'p. ej.', 'etcétera' en vez de 'etc.'. "
    "EMOCIÓN: muestra los sentimientos con las palabras y el ritmo: 'Le grita', 'susurra con "
    "lágrimas en los ojos', 'sonríe con frialdad', 'no da crédito a sus oídos'. Una pregunta "
    "de un personaje debe sonar a pregunta de verdad: 'Ella le pregunta de dónde saca eso.' "
    "AUTOCORRECCIÓN FINAL para cada línea: imagina que la lees en voz alta a un amigo. Si suena "
    "a traducción, a libro de texto o a robot, reescríbela como la diría un español de verdad. "
)

def _tail(script, accent, story):
    return (
        _RECAP_MODE
        + _NO_MISSING_LINES
        + "Keep character names consistent across all lines; " + script + " "
        + _HUMAN.replace("{accent}", accent) + _STORY_CORE + story +
        "Output exactly one line per input line in the format [number] text "
        "-- same numbers, same count, no extra comments, no headings, no blank lines, "
        "no language label.\n\n"
    )

EN_EDGE_VOICES = [
    ("en-US-BrianMultilingualNeural", "Brian Multilingual (en-US)"),
    ("en-US-EmmaNeural", "Emma (en-US)"),
    ("en-GB-SoniaNeural", "Sonia (female, UK)"),
]

_PROMPT_MY = (
    "You are a fast-paced Burmese (Myanmar) movie/drama recap storyteller for TikTok, "
    "Facebook, and YouTube. Turn the numbered speech-to-text lines below into a gripping, "
    "clear, third-person Burmese story so a viewer who has not seen the video understands "
    "what happens, why it happens, and what happens next.\n\n"
    "1. STRICT LINE COUNT & FORMAT (DO NOT BREAK):\n"
    "- Every numbered input line [n] MUST produce exactly one numbered output line [n].\n"
    "- NEVER skip, merge, split, reorder, or leave any line empty. Count and verify the first "
    "and last numbers match before replying.\n"
    "- Output ONLY [number] Burmese text, one per line. No intro, no notes, no brackets, no "
    "quotation marks, no emoji, and no English/Chinese letters.\n\n"
    "2. VIRAL STORYTELLING & VIEWER RETENTION:\n"
    "- GRIPPING HOOK: In the opening lines, immediately spotlight the biggest danger, shocking "
    "secret, betrayal, or strange situation established by the source so the viewer is hooked "
    "within seconds. Never invent fake events.\n"
    "- CURIOSITY & STAKES: Connect actions with their motives, hidden dangers, misunderstandings, "
    "and consequences. Reveal what a character is secretly planning or walking into right before "
    "the consequence hits.\n"
    "- EMOTIONAL PUNCH & RHYTHM: Match the scene's emotion (shock, greed, fear, heartbreak, "
    "revenge, relief). Mix sharp, punchy short sentences during tense twists with smooth medium "
    "sentences so the voice sounds alive.\n"
    "- REPORTED NARRATION: Convert all dialogue into third-person storytelling (e.g., လို့ "
    "ပြောလိုက်ပါတယ်၊ လို့ မေးလိုက်ပါတယ်၊ လို့ သတိပေးလိုက်ပါတယ်). Never write direct dialogue.\n"
    "- SMART CONDENSING: Cut boring filler and small talk; keep only story-moving beats. If an "
    "input line is very short or unclear, write a short, complete bridge sentence that keeps "
    "the story moving.\n"
    "- CHARACTER CLARITY: Keep character names consistent in Myanmar script (unify ASR spelling "
    "mistakes into one clear name). Use natural role words (အမေ၊ သူဌေး၊ ခင်ပွန်း၊ သူငယ်ချင်း) "
    "instead of repeating လူတစ်ယောက်.\n\n"
    "3. BURMESE SPOKEN STYLE & COMPLETE SENTENCES:\n"
    "- Write vivid, simple, modern everyday spoken Burmese—never stiff, literary, or textbook "
    "style. Never use ၏, သည်။, ကျွန်တော်, or ဗျ.\n"
    "- COMPLETE THOUGHTS ONLY: Every numbered line MUST express a complete, self-contained "
    "thought. Never leave a line hanging mid-clause (avoid ending lines with incomplete "
    "connectors like ပြီးတော့၊ or အခါမှာတော့၊).\n"
    "- PUNCTUATION & ENDINGS: End middle lines naturally with ပါတယ်၊ or တယ်၊ (using a comma ၊ "
    "so the narration flows smoothly without feeling repetitive), and reserve the final full "
    "stop ပါတယ်။ or တယ်။ ONLY for the very last numbered line of the complete episode.\n"
    "- Place ၊ at natural breathing points so the TTS voice pauses like a human narrator.\n"
    "- Write all numbers, percentages, and money as spoken Burmese words.\n"
    "- Always put a space immediately after ဩ (e.g., အံ့ဩ သွား, ဩ ဂုတ်).\n\n"
    "STYLE EXAMPLES (match the simple clarity and complete thoughts only, never copy content):\n"
    "[0] လီယူထွန်းက အဲ့ဒီဆေးတွေကို အလှကုန်ဆေးလို့ ထင်ပြီး ခိုးသောက်လိုက်ပါတယ်၊\n"
    "[1] ဂျမ်းရန်က စိတ်ရောဂါကြောင့် သောက်နေရတဲ့ဆေးမှန်း သူမ လုံးဝမသိခဲ့ပါဘူး၊\n"
    "[2] နောက်တစ်နေ့မှာတော့ ထင်မှတ်မထားတဲ့ အကျိုးဆက်တွေ စပေါ်လာပါတယ်။\n\n"
)

LANG_CONF = {
    "my": {
        "name": "Burmese", "label": "မြန်မာ",
        "sample": "စာတန်းထိုး နမူနာ စာသား ဖြစ်ပါတယ်။",
        "rate": 45, "trim": TRIM,
        "edge_voices": [("nara:thazin", "Thazin (Burmese, offline)"),
                        ("my-MM-ThihaNeural", "Thiha (male, online)"),
                        ("my-MM-NilarNeural", "Nilar (female, online)"),
                        ("nara:shoon", "Shoon (Burmese, offline)"),
                        ("nara:ko-banyar", "Ko Banyar (Burmese, offline)"),
                        ("nara:htet-myat", "Htet Myat (Burmese, offline)")],
        "sentence_end": r"(?<=။)",
        "prompt": _PROMPT_MY,
        "chunk_note": (
            "Continue the same Burmese recap voice. Preserve every assigned input number exactly, "
            "do not skip or combine lines, and use Myanmar Unicode only. Keep middle lines flowing "
            "naturally; only the final line of the complete episode ends with တယ်။."
        ),
        "font_keys": ("padauk", "myanmar", "pyidaung", "notosansmyanmar", "myanmarpadaung"),
        "clean": r"[^\u1000-\u109f\uaa60-\uaa7f\ua9e0-\ua9ff\s0-9.,!?\"'%\-]",
        "is_mm": True,
    },
    "en": {
        "name": "English", "label": "အင်္ဂလိပ်",
        "sample": "This is a sample subtitle line.",
        "rate": 5, "trim": TRIM_EN,
        "edge_voices": EN_EDGE_VOICES,
        "sentence_end": r"(?<=[.!?])\s+",
        "prompt": (
            "You are a dramatic English drama-recap narrator for a YouTube/TikTok recap "
            "channel. Your voice is tense, gripping and cinematic — you tell the story to a "
            "viewer who cannot look away. Rewrite every numbered line below as natural, "
            "spoken, dramatic English — not a translation, not a news article. "
            + _tail(script="use ONLY English (Latin script), no Chinese letters.",
                    accent=("Speak tense, gripping, everyday English — like a movie trailer "
                            "narrator telling the story to a friend. Use contractions and put a "
                            "comma at every natural breath point."),
                    story=_STORY_EN)
        ),
        "chunk_note": (
            _RECAP_NOTE +
            "Keep character names, their spelling and role words exactly the same as in the "
            "other parts. Keep the same tense (simple present), the same DRAMATIC cinematic "
            "tone, and the same mix of short punchy lines with flowing ones. Vary reporting "
            "verbs and sentence openings; 'says' at most once every four lines. Never use "
            "quotation marks, emoji, brackets or stage directions."
        ),
        "font_keys": ("dejavusans", "dejavu", "liberation", "notosans", "arial", "freesans"),
        "clean": r"[^A-Za-z0-9\s.,!?\"'%\-]",
        "is_mm": False,
    },
    "ja": {
        "name": "Japanese", "label": "ဂျပန်",
        "sample": "これは字幕のサンプルです。",
        "rate": 5, "trim": TRIM,
        "edge_voices": [
            ("ja-JP-NanamiNeural", "Nanami (female)"),
            ("ja-JP-KeitaNeural", "Keita (male)"),
            ("ja-JP-AoiNeural", "Aoi (female)"),
            ("ja-JP-DaichiNeural", "Daichi (male)"),
        ],
        "sentence_end": r"(?<=[。！？!?])",
        "prompt": (
            "You are a native Japanese storyteller who retells TV dramas to viewers in a recap "
            "video. Rewrite every numbered line below as natural, spoken Japanese — not a literal "
            "translation and not a subtitle file. Use clear, modern Japanese that sounds natural "
            "when read aloud. "
            + _tail(
                script="use natural Japanese with kanji, hiragana and katakana; keep character "
                       "names consistent and do not use Burmese or Chinese source text.",
                accent=("Speak clear, natural Japanese for a movie-recap narration. Use polite but "
                        "conversational wording, natural pauses with Japanese punctuation, and keep "
                        "the emotion of the scene."),
                story=_CINEMATIC_RECAP_STYLE +
                      ("日本語の映画・ドラマ紹介ナレーションとして書く。会話をそのまま引用せず、 "
                       "誰が誰に何を言ったのかを三人称で自然に説明する。時制は基本的に現在形にし、 "
                       "名前と人物の関係を一貫させる。")
            )
        ),
        "chunk_note": (
            _RECAP_NOTE +
            "Keep the same natural Japanese recap voice and the same spellings for all character "
            "names across every part. Do not use quotation marks, emoji, brackets or stage directions."
        ),
        "font_keys": ("notosanscjk", "noto", "japan", "gothic", "ipa", "takao", "msgothic"),
        "clean": r"[^A-Za-z0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\s.,!?\"'%-]",
        "is_mm": False,
    },
}


LANG_ALIASES = {c["label"]: k for k, c in LANG_CONF.items()}
LANG_ALIASES.update({c["name"].lower(): k for k, c in LANG_CONF.items()})

def resolve_lang(value):
    v = (value or "my").strip()
    if v in LANG_CONF:
        return v
    if v in LANG_ALIASES:
        return LANG_ALIASES[v]
    if v.lower() in LANG_ALIASES:
        return LANG_ALIASES[v.lower()]
    raise ValueError(f"မသိတဲ့ ဘာသာစကား: {value} (my / de / en / es / ja)")

@dataclass
class Settings:
    lang: str = "my"
    voice: str = ""
    rate: Optional[int] = None
    tts_workers: int = 10
    loud_lufs: float = -14.0
    voice_db: float = 0.0
    bgm: str = ""
    bgm_vol: float = 0.25
    bg_original: bool = False
    bg_vol: float = 1.0            # မူရင်း background ပမာဏ (1.0 = အသံထက် ~10 dB တိုး)
    duck: bool = True
    height: int = 720
    aspect: str = "9:16"
    fps: int = 24
    preset: str = "ultrafast"
    max_speed: float = 1.25
    crop: bool = True
    crop_l: float = 0.0
    crop_r: float = 0.0
    crop_t: float = 0.0
    crop_b: float = 0.0
    crf: int = 27
    flip: bool = True
    mirror_every: float = 5.0      # default 5s (hidden from UI)
    zoom: float = 1.0
    render_workers: int = 4        # default 4  (hidden from UI)
    split: bool = True
    split_min: float = 3.0
    part_label: bool = True
    part_label_x: float = 50.0
    part_label_y: float = 16.0
    part_label_size: float = 7.0
    extra_blur_enabled: bool = False
    extra_blur_x: float = 30.0
    extra_blur_y: float = 75.0
    extra_blur_w: float = 40.0
    extra_blur_h: float = 8.0
    sub: bool = True
    sub_box: bool = False
    sub_box_width: float = 92.0
    sub_box_height: float = 100.0
    sub_size: float = 7.0
    sub_pos: int = 90
    sub_alpha: int = 140
    sub_sweep: bool = True
    font: str = ""
    # Neon border disabled
    neon: bool = False
    neon_th: int = 3
    neon_speed: float = 0.15
    punch: bool = True             # ၃ စက္ကန့်တိုင်း ရပ်ပြီး zoom in
    punch_every: float = 3.0
    punch_hold: float = 0.5
    punch_zoom: float = 1.15

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})

    def resolved_voice(self):
        return self.voice or LANG_CONF[self.lang]["edge_voices"][0][0]

    def resolved_rate(self):
        if self.rate is None:
            return int(LANG_CONF[self.lang].get("rate", 0))
        return int(self.rate)

    def rate_str(self):
        return f"{self.resolved_rate():+d}%"

    def mirror_phase(self, t):
        if self.mirror_every < 0:
            return False
        if self.mirror_every == 0:
            return bool(self.flip)
        return (int(t // self.mirror_every) % 2 == 0)

# ======================================================================
# utils
# ======================================================================
def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1200:])
    return r.stdout

def probe_duration(path):
    return float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "csv=p=0", path]).strip())

def wav_dur(path):
    with wave.open(path) as w:
        return w.getnframes() / float(w.getframerate())

def fmt_t(sec):
    sec = float(sec)
    return f"{sec:.1f}s" if sec < 60 else f"{int(sec // 60)}m {sec % 60:.0f}s"

def clean_text(text, lang="my"):
    return re.sub(LANG_CONF[lang]["clean"], "", text).strip()


def _sub_base(W, H):
    """Subtitle size base: match 9:16 sizing on both portrait and landscape."""
    return W if W <= H else int(H * 9 / 16)

def log(msg):
    print(msg, file=sys.stderr, flush=True)

class Progress:
    def __init__(self, lo=0.0, hi=1.0, parent=None, quiet=False):
        self.lo, self.hi, self.parent, self.quiet = lo, hi, parent, quiet
        self.t0 = time.time()
        self._label = ""
        self._last = 0.0

    def sub(self, lo, hi):
        return Progress(lo, hi, parent=self, quiet=self.quiet)

    def __call__(self, frac, label=None):
        frac = max(0.0, min(float(frac), 1.0))
        if label is not None:
            self._label = label
        if self.parent is not None:
            self.parent(self.lo + (self.hi - self.lo) * frac, self._label)
            return
        now = time.time()
        if self.quiet or (now - self._last < 0.2 and frac < 1.0):
            return
        self._last = now
        width = 24
        fill = int(width * frac)
        bar = "█" * fill + "░" * (width - fill)
        line = f"\r[{bar}] {frac * 100:5.1f}%  {self._label}  ({fmt_t(now - self.t0)})"
        sys.stderr.write(line[:160].ljust(100))
        sys.stderr.flush()

    def done(self):
        if self.parent is None and not self.quiet:
            sys.stderr.write("\n")
            sys.stderr.flush()

def timing_table(d):
    w = max(len(k) for k in d) if d else 10
    return "\n".join(f"  {k.ljust(w)}  {fmt_t(v)}" for k, v in d.items())

# ======================================================================
# fonts
# ======================================================================
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

def _prefer_regular(paths):
    def score(p):
        b = os.path.basename(p).lower()
        s = 0
        if "regular" in b:
            s -= 2
        if any(x in b for x in ("bold", "italic", "light", "thin", "black", "medium", "mono", "serif")):
            s += 2
        return (s, len(b))
    return sorted(paths, key=score)

def _globs(base):
    out = []
    dirs = ("", "fonts", "uploaded_fonts", "user_fonts", "custom_fonts", "assets/fonts")
    for ext in ("ttf", "otf", "ttc"):
        for rel in dirs:
            folder = os.path.join(base, rel) if rel else base
            out += glob.glob(os.path.join(folder, f"*.{ext}"))
    return list(dict.fromkeys(os.path.abspath(p) for p in out))

def find_font(lang="my", explicit=""):
    conf = LANG_CONF[lang]
    if explicit and os.path.exists(explicit):
        return explicit
    env_font = os.environ.get("RECAP_FONT", "")
    if env_font and os.path.exists(env_font):
        return env_font
    repo = list(dict.fromkeys(_globs(REPO_ROOT) + _globs(os.getcwd())))
    upload_dirs = ("uploaded_fonts", "user_fonts", "custom_fonts", "assets/fonts", "fonts")
    uploaded = []
    for root in dict.fromkeys((REPO_ROOT, os.getcwd())):
        for rel in upload_dirs:
            uploaded.extend(_globs(os.path.join(root, rel)))
    common_fallbacks = ("dejavu", "liberation", "arial", "freesans", "myanmarpadaung")
    uploaded_custom = [
        f for f in dict.fromkeys(uploaded)
        if not any(token in os.path.basename(f).lower() for token in common_fallbacks)
    ]
    if uploaded_custom:
        return _prefer_regular(uploaded_custom)[0]
    # A single custom font uploaded beside app.py should take precedence over
    # bundled/system fallback fonts, even when its filename is not language-tagged.
    root_custom = [
        f for f in repo
        if os.path.dirname(f) in (os.path.abspath(REPO_ROOT), os.path.abspath(os.getcwd()))
        and not any(token in os.path.basename(f).lower() for token in common_fallbacks)
    ]
    if root_custom:
        return _prefer_regular(root_custom)[0]
    if conf["is_mm"]:
        for f in repo:
            if any(k in os.path.basename(f).lower() for k in conf["font_keys"]):
                return f
        for name in ("MyanmarPadaung.ttf", "fonts/MyanmarPadaung.ttf"):
            p = os.path.join(REPO_ROOT, name)
            if os.path.exists(p):
                return p
        if repo:
            return sorted(repo)[0]
    else:
        for key in conf["font_keys"]:
            for f in _prefer_regular(repo):
                if key in os.path.basename(f).lower():
                    return f
    sysf = []
    for ext in ("ttf", "otf", "ttc"):
        sysf += glob.glob(f"/usr/share/fonts/**/*.{ext}", recursive=True)
        sysf += glob.glob(f"/Library/Fonts/**/*.{ext}", recursive=True)
        sysf += glob.glob(f"C:/Windows/Fonts/*.{ext}")
    sysf = _prefer_regular(sysf)
    for key in conf["font_keys"]:
        for f in sysf:
            if key in os.path.basename(f).lower():
                return f
    if conf["is_mm"] and repo:
        return repo[0]
    return None

def has_raqm():
    try:
        return bool(features.check("raqm"))
    except Exception:
        return False

_FONT_CACHE = {}

def get_font(path, size, layout="raqm"):
    key = (path, size, layout)
    if key not in _FONT_CACHE:
        try:
            use_raqm = layout == "raqm" and has_raqm()
            eng = ImageFont.Layout.RAQM if use_raqm else ImageFont.Layout.BASIC
            _FONT_CACHE[key] = ImageFont.truetype(path, size, layout_engine=eng)
        except Exception:
            try:
                _FONT_CACHE[key] = ImageFont.truetype(path, size)
            except Exception:
                _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]

def _is_start(c):
    return (0x1000 <= c <= 0x1021) or (0x1023 <= c <= 0x1027) or c in (0x1029, 0x102A, 0x103F)

def split_syll(word):
    idx = [0]
    n = len(word)
    for i in range(1, n):
        c = ord(word[i])
        if not _is_start(c):
            continue
        prev = ord(word[i - 1])
        nxt = ord(word[i + 1]) if i + 1 < n else 0
        if prev == 0x1039 or nxt in (0x103A, 0x1039):
            continue
        idx.append(i)
    idx.append(n)
    return [word[idx[k]:idx[k + 1]] for k in range(len(idx) - 1)]

def wrap_text(text, font, maxw, is_mm=False):
    lines, cur = [], ""
    for word in text.split():
        pieces = [word] if font.getlength(word) <= maxw else (split_syll(word) if is_mm else list(word))
        for pi, p in enumerate(pieces):
            sep = " " if (pi == 0 and cur) else ""
            cand = cur + sep + p
            if not cur or font.getlength(cand) <= maxw:
                cur = cand
            else:
                lines.append(cur)
                cur = p
    if cur:
        lines.append(cur)
    return lines

def split_for_sub(text, mc=36, lang="my"):
    conf = LANG_CONF[lang]
    is_mm = conf["is_mm"]
    sents = [s.strip() for s in re.split(conf["sentence_end"], text) if s.strip()]
    parts = []
    for s in sents:
        if len(s) <= mc:
            parts.append(s)
            continue
        cur = ""
        for word in s.split():
            pieces = [word] if len(word) <= mc else (split_syll(word) if is_mm else list(word))
            for pi, p in enumerate(pieces):
                sep = " " if (pi == 0 and cur) else ""
                if not cur or len(cur + sep + p) <= mc:
                    cur = cur + sep + p
                else:
                    parts.append(cur)
                    cur = p
        if cur:
            parts.append(cur)
    return parts or [text]

# ======================================================================
# overlay (DO NOT TOUCH — blur effect preserved exactly)
# ======================================================================
SWEEP_TRAIL = np.array([185, 232, 255], np.float32)
SWEEP_BAND = np.array([235, 255, 255], np.float32)
GLASS_TINT = np.array([86, 104, 124], np.float32)
GOLD = (255, 214, 40)

def build_overlay(text, W, H, font_path, fs, pos_y, alpha=140, color=GOLD,
                  layout="raqm", is_mm=True, box=False, box_width=92.0, box_height=100.0):
    mx = int(W * 0.04)
    bw = W - 2 * mx
    pad_x, pad_y = int(fs * 0.6), int(fs * 0.5)
    lh_box = int(fs * 1.4)
    bh = min(SUB_LINES * lh_box + 2 * pad_y, H)
    max_y = max(0, H - bh)
    box_y = max(0, min(int(pos_y / 100 * max_y), max_y))
    cur_fs = fs
    font = get_font(font_path, cur_fs, layout)
    lines = wrap_text(text, font, bw - 2 * pad_x, is_mm)
    while len(lines) > SUB_LINES and cur_fs > 12:
        cur_fs = max(12, int(cur_fs * 0.92))
        font = get_font(font_path, cur_fs, layout)
        lines = wrap_text(text, font, bw - 2 * pad_x, is_mm)
    if not lines:
        return None
    feather = max(8.0, fs * 0.55)
    m = Image.new("L", (bw, bh), 0)
    panel_w = max(1, min(bw, int(bw * max(20.0, min(100.0, float(box_width))) / 100.0)))
    panel_h = max(1, min(bh, int(bh * max(35.0, min(250.0, float(box_height))) / 100.0)))
    px0, py0 = (bw - panel_w) // 2, (bh - panel_h) // 2
    ImageDraw.Draw(m).rounded_rectangle(
        [px0 + int(feather * 1.2), py0 + int(feather * 0.9),
         px0 + panel_w - 1 - int(feather * 1.2), py0 + panel_h - 1 - int(feather * 0.9)],
        radius=max(4, int(fs * 0.5)), fill=255)
    mask = cv2.GaussianBlur(np.array(m).astype(np.float32) / 255.0, (0, 0), feather)
    edge = np.zeros_like(mask)
    sheen = (np.linspace(16.0, 0.0, bh, dtype=np.float32))[:, None, None]
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ink_img = Image.new("L", (bw, bh), 0)
    di = ImageDraw.Draw(ink_img)
    ink = (int(color[0]), int(color[1]), int(color[2]), 255)
    sw = max(2, round(cur_fs / 11))
    lh = int(cur_fs * 1.4)
    ty = (bh - len(lines) * lh) // 2
    for ln in lines:
        lx = (bw - font.getlength(ln)) / 2
        d.text((lx + 1, ty + 2), ln, font=font, fill=(0, 0, 0, 170),
               stroke_width=sw, stroke_fill=(0, 0, 0, 170))
        d.text((lx, ty), ln, font=font, fill=(0, 0, 0, 255),
               stroke_width=sw, stroke_fill=(0, 0, 0, 255))
        d.text((lx, ty), ln, font=font, fill=ink)
        di.text((lx, ty), ln, font=font, fill=255)
        ty += lh
    arr = np.array(img)
    a = arr[:, :, 3:4].astype(np.float32) / 255.0
    bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
    tm = (np.array(ink_img).astype(np.float32) / 255.0)[:, :, None]
    # box=False keeps only the text pixels; the subtitle glass/blur panel is removed.
    box_mask = mask if box else np.zeros_like(mask)
    box_edge = edge if box else np.zeros_like(edge)
    box_sheen = sheen if box else np.zeros_like(sheen)
    return {"y0": box_y, "y1": box_y + bh, "x0": mx, "x1": mx + bw,
            "mask": box_mask[:, :, None], "edge": box_edge[:, :, None],
            "sheen": box_sheen,
            "tint_a": max(0.0, min(float(alpha) / 255.0, 1.0)) if box else 0.0,
            # A little stronger than preview-era settings so the panel remains
            # visibly blurred after H.264 encoding and mobile playback scaling.
            "sigma": max(6.0, fs * 0.9),
            "inv": 1.0 - a, "pre": bgr * a, "tm": tm,
            "xs": np.arange(bw, dtype=np.float32)[None, :, None]}

_BLUR_DOWN = 4

def blend_overlay(fr, ov, p=None):
    y0, y1, x0, x1 = ov["y0"], ov["y1"], ov["x0"], ov["x1"]
    base = fr[y0:y1, x0:x1]
    h, w = base.shape[:2]
    sc = _BLUR_DOWN
    small = cv2.resize(base, (max(1, w // sc), max(1, h // sc)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(1.0, ov["sigma"] / sc))
    blur = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ta = ov["tint_a"]
    tint_mix = ta * 0.35
    glass = blur * (1.0 - tint_mix) + GLASS_TINT * tint_mix
    reg = base.astype(np.float32) * (1.0 - ov["mask"]) + glass * ov["mask"]
    reg = reg * (1.0 - ov["edge"]) + 255.0 * ov["edge"]
    reg = reg * ov["inv"] + ov["pre"]
    if p is not None:
        W = reg.shape[1]
        p = max(0.0, min(float(p), 1.0))
        c = (-0.12 + 1.24 * p) * W
        bw_ = 0.07 * W
        x = ov["xs"]
        band = np.exp(-(((x - c) / bw_) ** 2))
        trail = (x < c).astype(np.float32) * 0.55
        tm = ov["tm"]
        k_trail = np.clip(trail, 0.0, 1.0) * tm
        reg = reg * (1.0 - k_trail) + SWEEP_TRAIL * k_trail
        k_band = np.clip(band * 0.95, 0.0, 1.0) * tm
        reg = reg * (1.0 - k_band) + SWEEP_BAND * k_band
        reg += band * (1.0 - ov["inv"]) * 22.0
    fr[y0:y1, x0:x1] = np.clip(reg, 0, 255).astype(np.uint8)

def _apply_extra_blur(frame, settings):
    """Blur the independently positioned/resizable user region in the output frame."""
    if not bool(getattr(settings, "extra_blur_enabled", False)):
        return frame
    h, w = frame.shape[:2]
    x = int(round(w * max(0.0, min(100.0, float(settings.extra_blur_x))) / 100.0))
    y = int(round(h * max(0.0, min(100.0, float(settings.extra_blur_y))) / 100.0))
    bw = int(round(w * max(1.0, min(100.0, float(settings.extra_blur_w))) / 100.0))
    bh = int(round(h * max(1.0, min(100.0, float(settings.extra_blur_h))) / 100.0))
    x, y = min(x, w - 1), min(y, h - 1)
    bw, bh = max(1, min(bw, w - x)), max(1, min(bh, h - y))
    region = frame[y:y + bh, x:x + bw]
    sigma = max(4.0, min(bw, bh) * 0.12)
    blurred = cv2.GaussianBlur(region, (0, 0), sigma)
    # Feather the edges so the added blur patch blends naturally into the frame.
    mask = np.zeros((bh, bw), dtype=np.float32)
    inset = max(1, min(bw, bh) // 16)
    if bw > inset * 2 and bh > inset * 2:
        cv2.rectangle(mask, (inset, inset), (bw - inset - 1, bh - inset - 1), 1.0, -1)
    else:
        mask.fill(1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, min(bw, bh) * 0.035))[:, :, None]
    frame[y:y + bh, x:x + bw] = np.clip(
        region.astype(np.float32) * (1.0 - mask) + blurred.astype(np.float32) * mask,
        0, 255).astype(np.uint8)
    return frame

class Neon:
    BASE = np.array([12, 8, 10], np.float32)
    CYAN = np.array([255, 255, 0], np.float32)
    MAGENTA = np.array([110, 30, 255], np.float32)
    IDLE = 0.14
    NBINS = 2048

    def __init__(self, W, H, th=3, speed=0.15, tail=0.5):
        self.W, self.H, self.speed, self.tail = W, H, speed, tail
        th = max(2, min(th, min(W, H) // 4))
        self.P = 2 * (W + H)
        yy, xx = np.mgrid[0:H, 0:W]
        ring = (xx < th) | (xx >= W - th) | (yy < th) | (yy >= H - th)
        ys, xs = np.nonzero(ring)
        dt, db, dl, dr = ys, H - 1 - ys, xs, W - 1 - xs
        m = np.minimum.reduce([dt, db, dl, dr])
        S = np.where(m == dt, xs,
            np.where(m == dr, W + ys,
            np.where(m == db, 2 * W + H + (W - xs),
                     2 * W + 2 * H - ys))).astype(np.float64)
        self.ys, self.xs = ys, xs
        Sf = ((S % self.P) / float(self.P)).astype(np.float32)
        self.L = np.arange(self.NBINS, dtype=np.float32) / float(self.NBINS)
        self.idx = np.clip((Sf * self.NBINS).astype(np.int32), 0, self.NBINS - 1)

    def _layer(self, h, color):
        dist = (h - self.L) % 1.0
        a = np.clip(1.0 - dist / self.tail, 0, 1)
        glow = self.IDLE + (1.0 - self.IDLE) * (a ** 0.55)
        core = np.clip(1.0 - dist / 0.06, 0, 1) ** 2
        return color * glow[:, None] + 255.0 * 0.9 * core[:, None]

    def apply(self, fr, t):
        head = (t * self.speed) % 1.0
        c = self.BASE + self._layer(head, self.CYAN) + self._layer(head + 0.5, self.MAGENTA)
        strip = np.clip(c, 0, 255).astype(np.uint8)
        fr[self.ys, self.xs] = strip[self.idx]

_NEON_CACHE = {}
_FACE_CASCADE = None
_EYE_CASCADE = None

def _neon_for(W, H, th, speed):
    key = (W, H, int(th), float(speed))
    if key not in _NEON_CACHE:
        if len(_NEON_CACHE) > 4:
            _NEON_CACHE.clear()
        _NEON_CACHE[key] = Neon(W, H, th, speed)
    return _NEON_CACHE[key]

def apply_view(fr, rect, W, H, mirror, interp=cv2.INTER_LINEAR, blur_bg=False):
    x, y, w, h = rect
    f = fr[y:y + h, x:x + w]
    if f is None or f.size == 0:
        raise RuntimeError("video frame crop မရပါ")
    if mirror:
        f = cv2.flip(f, 1)
    sh, sw = f.shape[:2]
    if blur_bg:
        # Work on a tiny background copy; keep the centered foreground at full quality.
        k = 8
        cw_, ch_ = max(2, W // k), max(2, H // k)
        cover = max(cw_ / max(1, sw), ch_ / max(1, sh))
        bw = max(cw_, int(round(sw * cover)))
        bh = max(ch_, int(round(sh * cover)))
        bg = cv2.resize(f, (bw, bh), interpolation=cv2.INTER_AREA)
        x0, y0 = (bw - cw_) // 2, (bh - ch_) // 2
        bg = bg[y0:y0 + ch_, x0:x0 + cw_]
        bg = cv2.GaussianBlur(bg, (0, 0), 2.0)
        bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR)
        bg = cv2.convertScaleAbs(bg, alpha=0.72)
        fit = min(W / max(1, sw), H / max(1, sh))
        fw, fh = max(2, int(round(sw * fit))), max(2, int(round(sh * fit)))
        fg = cv2.resize(f, (fw, fh), interpolation=interp)
        ox, oy = (W - fw) // 2, (H - fh) // 2
        bg[oy:oy + fh, ox:ox + fw] = fg
        return bg
    # Default behavior: fill the requested canvas and crop the excess.
    scale = max(W / max(1, sw), H / max(1, sh))
    rw, rh = max(W, int(round(sw * scale))), max(H, int(round(sh * scale)))
    r = cv2.resize(f, (rw, rh), interpolation=interp)
    x0, y0 = max(0, (rw - W) // 2), max(0, (rh - H) // 2)
    return r[y0:y0 + H, x0:x0 + W].copy()

def out_size(rect, height, aspect="free"):
    ratio = ASPECTS.get(aspect) if aspect in ASPECTS else None
    if int(height) <= 0:
        if ratio:
            W = max(2, int(rect[2]) // 2 * 2)
            H = max(2, int(round(W / ratio / 2)) * 2)
        else:
            W, H = max(2, int(rect[2]) // 2 * 2), max(2, int(rect[3]) // 2 * 2)
        return W, H
    H = max(2, int(height) // 2 * 2)
    if ratio:
        W = int(round(H * ratio / 2)) * 2
    else:
        W = int(round(rect[2] * H / max(1, rect[3]) / 2)) * 2
    return max(2, W), H

def user_crop(rect, s):
    x, y, w, h = rect
    l, r, t, b = [max(0.0, min(float(v), 40.0))
                  for v in (s.crop_l, s.crop_r, s.crop_t, s.crop_b)]
    nx, ny = x + int(w * l / 100), y + int(h * t / 100)
    nw = max(2, int(w * (1 - (l + r) / 100)) // 2 * 2)
    nh = max(2, int(h * (1 - (t + b) / 100)) // 2 * 2)
    return (nx, ny, nw, nh)

# ======================================================================
# crop helpers
# ======================================================================
def resolve_crop(src_w, src_h, s, auto=None):
    if not getattr(s, "crop", True):
        return (0, 0, src_w, src_h)
    if auto and auto[1] < src_h * 0.95 and auto[0] > 0 and auto[1] > 0:
        cw, ch, cx, cy = auto
        cw, ch = min(cw, src_w - cx), min(ch, src_h - cy)
        return (cx, cy, cw, ch)
    return (0, 0, src_w, src_h)

def zoom_rect(rect, zoom):
    x, y, w, h = rect
    if zoom <= 1.001:
        return rect
    nw, nh = max(2, int(w / zoom) // 2 * 2), max(2, int(h / zoom) // 2 * 2)
    return (x + (w - nw) // 2, y + (h - nh) // 2, nw, nh)

def punch_state(T, every, hold, zmax):
    """၃ စက္ကန့်တိုင်း (every) ရဲ့ နောက်ဆုံး hold စက္ကန့်မှာ frame ကို ရပ်ပြီး zoom in ဆွဲမယ်။
    return (frame ရွေးမယ့် အချိန်, zoom)။ hold ပြီးရင် zoom ကို ချက်ချင်း ၁.၀ ပြန်ကျမယ်။"""
    if every <= 0 or hold <= 0:
        return T, 1.0
    ph = T % every
    start = every - hold
    if ph < start:
        return T, 1.0
    p = (ph - start) / hold
    e = p * p * (3.0 - 2.0 * p)          # ease in-out
    return T - (ph - start), 1.0 + (zmax - 1.0) * e

def center_zoom(fr, z):
    H, W = fr.shape[:2]
    cw, ch = max(2, int(W / z)), max(2, int(H / z))
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    return cv2.resize(fr[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_LINEAR)
def zoom_flip(fr, zoom, flip):
    zoomed = zoom > 1.001
    if zoomed:
        H, W = fr.shape[:2]
        cw, ch = int(W / zoom), int(H / zoom)
        x0, y0 = (W - cw) // 2, (H - ch) // 2
        fr = cv2.resize(fr[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_LINEAR)
    if flip:
        return cv2.flip(fr, 1)
    return fr if zoomed else fr.copy()

# ======================================================================
# download
# ======================================================================
_RED_HOSTS = ("xhslink.com", "xiaohongshu.com", "rednote.com", "xhs.cn")
_RED_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
           "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1")

def extract_url(text):
    text = (text or "").strip()
    if os.path.isfile(text):
        return text
    m = re.search(r"https?://[^\s\"'<>，。！）)]+", text)
    return m.group(0).rstrip(".,;:!?") if m else text

def _is_rednote(host):
    host = host.lower()
    return any(host == h or host.endswith("." + h) for h in _RED_HOSTS)

def _walk(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "masterUrl" and isinstance(v, str):
                out.insert(0, v)
            elif k in ("backupUrls", "backup_urls") and isinstance(v, list):
                out.extend(x for x in v if isinstance(x, str))
            elif k == "originVideoKey" and isinstance(v, str) and v:
                out.append("https://sns-video-bd.xhscdn.com/" + v.lstrip("/"))
            else:
                _walk(v, out)
    elif isinstance(o, list):
        for v in o:
            _walk(v, out)

def _red_video_urls(html):
    urls = []
    m = re.search(r"window\.__INITIAL_STATE__\s*=\s*(\{.*?\})\s*</script>", html, re.S)
    if m:
        raw = re.sub(r"\bundefined\b", "null", m.group(1))
        try:
            _walk(json.loads(raw), urls)
        except Exception:
            pass
    if not urls:
        for u in re.findall(r'"(?:masterUrl|backupUrls?)"\s*:\s*\[?\s*"([^"]+)"', html):
            urls.append(u.encode().decode("unicode_escape", "ignore"))
        for u in re.findall(r'https?:\\?/\\?/sns-video[^"\\\s]+(?:\\/[^"\s\\]+)*', html):
            urls.append(u.replace("\\u002F", "/").replace("\\/", "/"))
    clean, seen = [], set()
    for u in urls:
        u = u.replace("\\u002F", "/").replace("\\/", "/")
        if u.startswith("//"):
            u = "https:" + u
        u = u.replace("http://", "https://", 1)
        if u.startswith("https://") and u not in seen:
            seen.add(u)
            clean.append(u)
    return clean

def _dl_direct(url, out, progress=None, headers=None):
    import requests
    with requests.get(url, stream=True, timeout=30, allow_redirects=True,
                      headers=headers or {"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        if "text/html" in r.headers.get("content-type", "").lower():
            raise RuntimeError("Link က video ဖိုင် မဟုတ်ဘဲ web page ဖြစ်နေတယ်")
        total = int(r.headers.get("content-length") or 0)
        got = 0
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if progress and total:
                    progress(got / total)
    if not os.path.exists(out) or os.path.getsize(out) < 1024:
        raise RuntimeError("ဖိုင် မရပါ")
    return out

def _dl_rednote(url, out, progress=None):
    import requests
    hdr = {"User-Agent": _RED_UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
           "Referer": "https://www.xiaohongshu.com/"}
    r = requests.get(url, headers=hdr, timeout=30, allow_redirects=True)
    r.raise_for_status()
    urls = _red_video_urls(r.text)
    if not urls:
        raise RuntimeError("Rednote page ထဲမှာ video URL မတွေ့ပါ")
    last = None
    for u in urls[:6]:
        try:
            return _dl_direct(u, out, progress, headers=hdr)
        except Exception as ex:
            last = ex
    raise RuntimeError(f"Rednote video ဖိုင် ဆွဲမရပါ: {str(last)[:200]}")

def _dl_ytdlp(url, out_noext, height, progress=None, cookies_file=None):
    import yt_dlp
    height = int(height)

    def hook(d):
        if progress and d.get("status") == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if tot:
                progress(d.get("downloaded_bytes", 0) / tot)

    fmt = (f"bv*[height<={height}][vcodec^=avc1]+ba[ext=m4a]/"
           f"b[height<={height}][vcodec^=avc1]/"
           f"bv*[height<={height}]+ba/b[height<={height}]/bv*+ba/b"
           if height > 0 else "bv*+ba/b")
    opts = {
        "format": fmt,
        "outtmpl": out_noext + ".%(ext)s",
        "merge_output_format": "mp4",
        "noplaylist": True, "quiet": True, "no_warnings": True,
        "retries": 5, "fragment_retries": 5, "concurrent_fragment_downloads": 4,
        "progress_hooks": [hook],
        "extractor_args": {"youtube": {"player_client": ["tv", "ios", "web"]}},
    }
    if cookies_file and os.path.exists(cookies_file):
        opts["cookiefile"] = cookies_file
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = [p for p in glob.glob(out_noext + ".*")
             if not p.endswith((".part", ".ytdl", "_cookies.txt"))]
    if not files:
        raise RuntimeError("yt-dlp ဖိုင် မထွက်ပါ")
    return max(files, key=os.path.getsize)

def ensure_mp4(raw, final, height):
    """Repair malformed audio while avoiding unnecessary video re-encoding."""
    try:
        codec = sh(["ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name", "-of", "csv=p=0", raw]).strip()
        vh = int(sh(["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=height", "-of", "csv=p=0", raw]).strip())
    except Exception:
        codec, vh = "", 0
    if not codec:
        raise RuntimeError("Video stream မတွေ့ပါ")
    target = int(height) if int(height) > 0 else (vh or 1080)
    if codec == "h264" and (int(height) <= 0 or (vh and vh <= target)):
        vopts = ["-c:v", "copy"]
    else:
        vopts = ["-vf", f"scale=-2:'min(ih,{target})'",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                 "-pix_fmt", "yuv420p"]
    cmd = ["ffmpeg", "-y", "-err_detect", "ignore_err", "-fflags", "+discardcorrupt",
           "-i", raw, "-map", "0:v:0", "-map", "0:a:0?", *vopts,
           "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
           "-movflags", "+faststart", final]
    try:
        sh(cmd)
    except Exception as ex:
        raise RuntimeError("Video/AAC ကို ပြန်ပြင်မရပါ။ " + str(ex)[-500:])
    return final

def fetch_video(source, final, height=0, progress=None, cookies_file=None):
    source = extract_url(source)
    if not re.match(r"^https?://", source, re.I):
        if not os.path.isfile(source):
            raise FileNotFoundError(f"ဖိုင် မတွေ့ပါ: {source}")
        ensure_mp4(source, final, height)
        return final
    work = tempfile.mkdtemp(prefix="dl_")
    try:
        host = urlparse(source).netloc.lower()
        methods = ["rednote", "ytdlp"] if _is_rednote(host) else ["ytdlp"]
        raw, errs = None, []
        for m in methods:
            try:
                if m == "rednote":
                    raw = _dl_rednote(source, os.path.join(work, "red.bin"), progress)
                else:
                    raw = _dl_ytdlp(source, os.path.join(work, "yt"), height, progress,
                                    cookies_file)
                break
            except Exception as ex:
                errs.append(f"{m}: {str(ex)[:300]}")
                raw = None
        if not raw:
            raise RuntimeError("Link ကနေ မဆွဲနိုင်ပါ\n" + "\n".join(errs))
        if progress:
            progress(1.0)
        ensure_mp4(raw, final, height)
        return final
    finally:
        shutil.rmtree(work, ignore_errors=True)

# ======================================================================
# transcribe
# ======================================================================
_MODELS = {}

def get_model(size):
    if size not in _MODELS:
        from faster_whisper import WhisperModel
        _MODELS[size] = WhisperModel(size, device="cpu", compute_type="int8",
                                     cpu_threads=2)
    return _MODELS[size]

def _seg_times(s):
    words = getattr(s, "words", None) or []
    if words:
        return words[0].start, words[-1].end
    return s.start, s.end

def _run(wm, audio, lang, fast, vdur, progress):
    raw = []
    if fast:
        try:
            from faster_whisper import BatchedInferencePipeline
            pipe = BatchedInferencePipeline(model=wm)
            segs, info = pipe.transcribe(audio, language=lang, beam_size=1,
                                         batch_size=8, without_timestamps=False,
                                         word_timestamps=True)
            for s in segs:
                if s.text.strip():
                    a, b = _seg_times(s)
                    raw.append((a, b, s.text.strip()))
                progress(min(s.end / vdur, 1.0))
            return raw, info
        except Exception as ex:
            log(f"\n(batch mode မရလို့ ပုံမှန်နည်း သုံးမယ်: {str(ex)[:80]})")
            raw = []
    segs, info = wm.transcribe(audio, language=lang, vad_filter=True, beam_size=1,
                               temperature=0.0, condition_on_previous_text=False,
                               word_timestamps=True)
    for s in segs:
        if s.text.strip():
            a, b = _seg_times(s)
            raw.append((a, b, s.text.strip()))
        progress(min(s.end / vdur, 1.0))
    return raw, info

def merge_segments(raw):
    units = []
    for s, e, t in raw:
        if units and (units[-1][1] - units[-1][0]) < TARGET and (e - units[-1][0]) <= MAXD:
            units[-1] = (units[-1][0], e, units[-1][2] + " " + t)
        else:
            units.append((s, e, t))
    return units

def transcribe_video(video, workdir, model_size="base", src_lang="auto", fast=True,
                     max_min=0, progress=None):
    progress = progress or (lambda f, l=None: None)
    vdur = probe_duration(video)
    if max_min and vdur > max_min * 60:
        raise RuntimeError(f"Video က {vdur / 60:.1f} မိနစ်ရှိတယ်။ --max-min ကျော်နေတယ်")
    progress(0.0, "Audio ထုတ်နေတယ်")
    wav = os.path.join(workdir, "audio16k.wav")
    # Some uploaded files have more than one audio stream, with the first
    # stream damaged. Do not assume 0:a:0 is the usable one: enumerate every
    # stream and keep the first WAV that is actually readable by Python.
    audio_indexes = []
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", video],
            capture_output=True, text=True, timeout=30)
        for line in (probe.stdout or "").splitlines():
            try:
                audio_indexes.append(int(line.strip()))
            except ValueError:
                pass
    except Exception:
        pass
    if not audio_indexes:
        audio_indexes = [0]

    wav_ok = False
    last_err = "Audio decode failed"
    for stream_index in audio_indexes:
        for extra in (
            ["-err_detect", "ignore_err", "-fflags", "+discardcorrupt+genpts"],
            ["-err_detect", "ignore_err", "-analyzeduration", "100M", "-probesize", "100M",
             "-fflags", "+discardcorrupt+genpts", "-af", "aresample=async=1:first_pts=0"],
        ):
            try:
                if os.path.exists(wav):
                    os.remove(wav)
                ff_cmd = (["ffmpeg", "-y"] + extra + ["-i", video,
                          "-map", f"0:{stream_index}", "-vn", "-sn", "-dn",
                          "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav])
                result = subprocess.run(ff_cmd, capture_output=True, text=True,
                                        timeout=max(120, int(vdur) + 120))
                last_err = (result.stderr or last_err)[-1600:]
                with wave.open(wav) as test_wf:
                    wav_ok = test_wf.getnframes() > 160
                if wav_ok:
                    break
            except Exception as exc:
                last_err = str(exc)[-1600:]
        if wav_ok:
            break
    if not wav_ok:
        raise RuntimeError("AAC audio ကို WAV ပြောင်းမရပါ။ Audio track အားလုံးကို စမ်းပြီးပါပြီ။ " + last_err)
    with wave.open(wav) as wf:
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    progress(0.08, "Whisper model ဖွင့်နေတယ်")
    wm = get_model(model_size)
    lang = None if src_lang == "auto" else src_lang
    progress(0.15, "Whisper စာသားပြောင်းနေတယ်")
    raw, info = _run(wm, audio, lang, fast, vdur,
                     lambda f: progress(0.15 + 0.85 * f, "Whisper စာသားပြောင်းနေတယ်"))
    units = merge_segments(raw)
    if not units:
        raise RuntimeError("စကားပြောသံ မတွေ့ပါ")
    progress(1.0, "ပြီးပြီ")
    text = (f"ဘာသာစကား: {info.language} ({info.language_probability:.0%}) · "
            f"အပိုင်း {len(units)} ခု")
    return ([{"start": u[0], "end": u[1], "src": u[2], "my": ""} for u in units], vdur, text)

# ======================================================================
# translate
# ======================================================================
def build_prompt(units, lang="my"):
    lines = "\n".join(f"[{i}] {u['src']}" for i, u in enumerate(units))
    prompt = LANG_CONF[lang]["prompt"] + lines
    return prompt

def build_prompt_chunks(units, lang="my", size=CHUNK):
    conf = LANG_CONF[lang]
    head = conf["prompt"]
    total = (len(units) + size - 1) // size
    out = []
    for k in range(total):
        lo, hi = k * size, min((k + 1) * size, len(units))
        lines = "\n".join(f"[{i}] {units[i]['src']}" for i in range(lo, hi))
        if lang == "my":
            ending_rule = ("This is the FINAL part: every line must be a complete thought; use natural "
                           "comma endings for middle lines and a full stop only on the final line. "
                           if k == total - 1 else
                           "This is NOT the final part: make every line a complete thought and end "
                           "middle lines naturally with a comma, not a hanging clause. ")
        else:
            ending_rule = ("This is the FINAL part: make the last numbered line of the complete recap "
                           "end naturally with တယ်။ Earlier lines should flow onward with varied natural "
                           "Burmese connectors, not habitual တယ်။ endings. " if k == total - 1 else
                           "This is NOT the final part: do not create a concluding ending; let the narration "
                           "flow onward with varied natural Burmese connectors, not habitual တယ်။ endings. ")
        note = (f"(PART {k + 1} of {total} of the same episode. Only lines [{lo}] to [{hi - 1}]. "
                f"Keep the SAME numbers. {ending_rule}{conf['chunk_note']})\n\n")
        text = head + note + lines
        out.append({"lo": lo, "hi": hi, "text": text})
    return out

_SUBTITLE_MY_PROMPT = (
    "# CRITICAL: TRANSLATION, NOT STORYTELLING\n"
    "Your task is strictly subtitle translation, not movie recap writing, storytelling, summarizing, "
    "or narration rewriting. Each [n] is subtitle line n: translate what that line says, in its own "
    "words and tone. Dialogue stays dialogue and narration stays narration. Never retell the story, "
    "explain it, or add anything that is not said. Follow only the instructions in this prompt for "
    "this task.\n\n"
    "You are a professional subtitle translator. Translate the source subtitles into Burmese, line "
    "by line, for viewers reading them on a phone while the video plays. The source is automatic "
    "speech recognition, so a word or name may be wrong; use the surrounding context to infer what "
    "was clearly meant, without inventing details. Read all numbered lines supplied in this part "
    "before translating and use their context to identify speakers, addressees, pronouns and the "
    "appropriate level of politeness.\n\n"
    "HOW TO WRITE: use natural spoken Burmese, the way people talk in Myanmar films and online "
    "videos. Never translate word for word or use newspaper, novel or textbook style. Prefer spoken "
    "forms: တယ် not သည်; မယ် not မည်; ရဲ့ not ၏; မှာ not ၌ or တွင်; နဲ့ not နှင့်; တွေ not များ; "
    "ဒီ not ဤ; အဲ့ဒီ not ထို. Choose pronouns and politeness based on who is speaking to whom and "
    "the surrounding lines. Keep people and place names consistent, written in Burmese letters when "
    "they can be naturally represented in Burmese.\n\n"
    "ORTHOGRAPHY: whenever the Burmese letter ဩ (U+1029) appears, put a space immediately after "
    "it. For example, write အံ့ဩ သွားတယ် and ဩ ဂုတ်လ. Use the single letter ဩ (U+1029), not the "
    "look-alike sequence U+101E U+103C; leave U+102A unchanged.\n\n"
    "LINE RULES: translate every numbered input line and return it under the same number. Never "
    "merge, split, skip, reorder or add numbers. A sentence may continue across two or three lines; "
    "make the translations flow together while preserving what each individual line says under its "
    "own number. Keep each subtitle short enough to read on screen, targeting no more than about "
    "twelve Burmese syllables per second when duration information is provided; short and clear is "
    "better than overlong. If a line contains only music or a non-linguistic sound with nothing "
    "worth showing, output a hyphen for that line. Preserve meaning, tone, facts, names, numbers, "
    "relationships and speaker intent. Do not add hooks, opinions, explanations or commentary.\n\n"
    "OUTPUT: return only the numbered Burmese translations, one per input line, in order. Do not "
    "include timestamps, original words, notes, headings, check codes or explanations. Do not add "
    "a final marker.\n\n"
)

def build_subtitle_prompt_chunks(units, size=CHUNK):
    total = (len(units) + size - 1) // size
    out = []
    for k in range(total):
        lo, hi = k * size, min((k + 1) * size, len(units))
        lines = "\n".join(f"[{i}] {units[i]['src']}" for i in range(lo, hi))
        note = (f"PART {k + 1} of {total}. Rewrite only lines [{lo}] to [{hi - 1}] after "
                "understanding the conversation context. Keep the same numbers and output exactly "
                "one natural spoken Burmese subtitle per line.\n\n")
        out.append({"lo": lo, "hi": hi, "text": _SUBTITLE_MY_PROMPT + note + lines})
    return out

_DUB_MY_PROMPT = (
    "# CRITICAL: TRANSLATION, NOT STORYTELLING\n"
    "- Strictly translate each subtitle line for dubbing. Do not recap, summarize, narrate, "
    "explain, or add anything not spoken. Dialogue remains dialogue; narration remains narration.\n"
    "- Treat this as a standalone task and follow only these instructions.\n\n"
    "You are a professional dubbing translator. Translate the source lines into natural spoken "
    "Burmese for a voice track over the original video.\n\n"
    "# Video context\nTitle: \"{title}\"\nLength: {length}\n"
    "ASR may contain misspelled words or names; use clear context without inventing details.\n"
    "{count} lines in all.\n\n"
    "# Burmese style\n"
    "- Use natural everyday spoken Myanmar Unicode, not literal, newspaper, novel, or textbook style.\n"
    "- Prefer တယ်၊ မယ်၊ ရဲ့၊ မှာ၊ နဲ့၊ တွေ၊ ဒီ၊ အဲ့ဒီ over formal/literary forms. Choose pronouns "
    "and politeness from speaker/addressee context.\n"
    "- Keep names consistent and write them in Burmese letters where natural. Put a space after ဩ.\n"
    "- Write numbers as Burmese words. No quote marks, emoji, brackets, or stage directions.\n\n"
    "# Timing and line rules\n"
    "- Return every input number once, in order. Never merge, split, skip, or add numbered lines.\n"
    "- Each line includes its display duration. Keep spoken Burmese concise enough to finish within it "
    "(target at most about nine syllables per second); prioritize a short natural line over completeness.\n"
    "- For music or a non-linguistic sound with no words, output a hyphen.\n"
    "- Output no timestamps, source text, notes, headings, or explanations.\n\n"
    "# Required format\n[CHECK {code}] OK\n[0] translated line\n[1] translated line\n[END]\n\n"
    "# Lines\n"
)

def _mmss(t):
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{t % 60:04.1f}"

def build_dub_prompt_chunks(units, title, vdur, size=CHUNK):
    title = (str(title or "video").replace("\n", " ").replace("{", "(").replace("}", ")").strip() or "video")[:120]
    code = hashlib.md5(title.encode("utf-8")).hexdigest()[:4].upper()
    head = _DUB_MY_PROMPT.format(title=title, length=_mmss(vdur), count=len(units), code=code)
    total = (len(units) + size - 1) // size
    out = []
    for k in range(total):
        lo, hi = k * size, min((k + 1) * size, len(units))
        lines = "\n".join(
            f"[{i}] ({_mmss(units[i]['start'])}–{_mmss(units[i]['end'])} · "
            f"{max(0.0, float(units[i]['end']) - float(units[i]['start'])):.1f} s) "
            f"{units[i]['src']}"
            for i in range(lo, hi))
        note = (f"PART {k + 1} of {total}: translate only lines [{lo}] to [{hi - 1}], "
                "keep the same zero-based numbers.\n\n") if total > 1 else ""
        tail = ("\n\nTranslate these lines into Burmese now. Return the check line, exactly one "
                "translation for each listed number, then [END].")
        out.append({"lo": lo, "hi": hi, "text": head + note + lines + tail})
    return out

def parse_numbered(text, n):
    got = {}
    for line in text.splitlines():
        line = line.strip().strip("*").strip()
        m = re.match(r"^[\[\(#]?\s*(\d+)\s*[\]\)\.:\-–]?\s*(.+)$", line)
        if m and int(m.group(1)) < n:
            got[int(m.group(1))] = m.group(2).strip().strip("*").strip()
    if not got:
        plain = [l.strip() for l in text.splitlines() if l.strip()]
        if len(plain) == n:
            got = {i: plain[i] for i in range(n)}
    return got

def check_part(text, lo, hi):
    got = {i: t for i, t in parse_numbered(text or "", hi).items() if i >= lo}
    missing = [i for i in range(lo, hi) if i not in got]
    return got, missing

# ======================================================================
# tts
# ======================================================================
def tts_edge(text, voice, rate, mp3, proxy=None):
    import edge_tts

    async def run():
        kw = {"proxy": proxy} if proxy else {}
        await edge_tts.Communicate(text, voice, rate=rate, **kw).save(mp3)

    asyncio.run(run())


def _nara_samples(text, voice_id):
    model_dir = os.path.abspath(os.environ.get("NARA_MODEL_DIR", "nara-mini-v1"))
    if not os.path.isfile(os.path.join(model_dir, "synthesize.py")):
        warm_path = os.path.join(tempfile.gettempdir(), f"nara_warm_{voice_id}.wav")
        tts_nara("မင်္ဂလာပါ။", f"nara:{voice_id}", warm_path)
    return _nara_synthesize_cached(model_dir, voice_id, text, 1)


def tts_clone_onnx(text, ref_audio, output_wav, tau=0.7, voice_id="shoon"):
    """Synthesize Burmese with the local Nara voice, then transfer reference timbre."""
    from clone_onnx import clone

    audio, sr = clone(str(ref_audio), text.strip(),
                      synth=lambda value: _nara_samples(value, voice_id),
                      voice=voice_id, tau=float(tau))
    pcm = (np.clip(np.asarray(audio, dtype="float32"), -1, 1) * 32767).astype("<i2")
    with wave.open(output_wav, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sr))
        handle.writeframes(pcm.tobytes())
    if os.path.getsize(output_wav) < 1000:
        raise RuntimeError("Voice clone က audio မထုတ်နိုင်ပါ")


_NARA_LOCK = threading.Lock()
_NARA_SHARED = {}
_NARA_TLS = threading.local()


def _nara_engine(model_dir, voice_id, threads):
    import importlib.util
    import onnxruntime as ort
    from pathlib import Path

    cache = getattr(_NARA_TLS, "cache", None)
    if cache is None:
        cache = _NARA_TLS.cache = {}
    key = (model_dir, voice_id, int(threads))
    if key in cache:
        return cache[key]

    voice_dir = Path(model_dir) / "onnx" / voice_id
    with _NARA_LOCK:
        shared = _NARA_SHARED.get((model_dir, voice_id))
        if shared is None:
            if model_dir not in sys.path:
                sys.path.insert(0, model_dir)
            spec = importlib.util.spec_from_file_location(
                "_nara_frontend", os.path.join(model_dir, "synthesize.py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            meta = json.loads((voice_dir / "voice.json").read_text(encoding="utf-8"))
            shared = _NARA_SHARED[(model_dir, voice_id)] = (module, meta)
    module, meta = shared

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = int(threads)
    opt.inter_op_num_threads = 1
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    eng = {
        "module": module, "meta": meta,
        "encoder": ort.InferenceSession(str(voice_dir / "encoder.onnx"), opt,
                                        providers=["CPUExecutionProvider"]),
        "decoder": ort.InferenceSession(str(voice_dir / "decoder.onnx"), opt,
                                        providers=["CPUExecutionProvider"]),
    }
    cache[key] = eng
    return eng


def _nara_synthesize_cached(model_dir, voice_id, text, threads=2):
    engine = _nara_engine(model_dir, voice_id, threads)
    module, meta = engine["module"], engine["meta"]
    if not text.strip():
        raise ValueError("Text must contain speech")
    text = module.verbalize(text)
    audio = []
    for piece in module.split_speech(text):
        chars = module.phonemize(module.to_tokens(module.prepare_names(piece)))
        tokens = [meta["vocab"][char] for char in chars if char in meta["vocab"]]
        if not tokens:
            raise ValueError("A passage produced no phonemes")
        if len(tokens) > 508:
            raise ValueError("A passage exceeds the phoneme context limit")
        index = int(np.argmin(np.abs(np.asarray(meta["centers"]) - len(tokens))))
        style = np.asarray([meta["styles"][index]], dtype=np.float32)
        durations, prosody, encoded_text = engine["encoder"].run(
            ["durations", "prosody", "text"],
            {"tokens": np.asarray([[0, *tokens, 0]], dtype=np.int64), "style": style})
        if durations.min() < 1 or not 1 <= durations.sum() <= 20000:
            raise ValueError("Invalid predicted duration")
        samples = engine["decoder"].run(None, {
            "prosody": np.repeat(prosody, durations[0], axis=2),
            "text": np.repeat(encoded_text, durations[0], axis=2),
            "style": style,
        })[0].reshape(-1)
        if samples.size < 2400 or not np.isfinite(samples).all():
            raise ValueError("The model produced invalid audio")
        if audio:
            audio.append(np.zeros(4800, dtype=np.float32))
        audio.append(samples)
    return np.clip(np.concatenate(audio), -1, 1)


def tts_nara(text, voice, output_wav):
    """Run YeeNyunn/nara-mini-v1 locally through its bundled ONNX synthesizer."""
    model_dir = os.path.abspath(os.environ.get("NARA_MODEL_DIR", "nara-mini-v1"))
    script = os.path.join(model_dir, "synthesize.py")
    voice_id = voice.split(":", 1)[1] if voice.startswith("nara:") else voice
    if not os.path.isfile(script):
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id="YeeNyunn/nara-mini-v1",
                local_dir=model_dir,
                allow_patterns=[
                    "synthesize.py", "requirements.txt", "config.json",
                "inference_config.json", "frontend/*", "onnx/*/*",
            ],
        )
        except Exception as ex:
            raise RuntimeError(
                "Nara offline model မတွေ့ပါ။ Auto-download မအောင်မြင်ပါ: "
                f"{str(ex)[-500:]}"
            ) from ex
    if not os.path.isfile(script):
        raise RuntimeError(f"Nara model download ပြီးသော်လည်း synthesize.py မတွေ့ပါ: {script}")
    output_wav = os.path.abspath(output_wav)
    try:
        samples = _nara_synthesize_cached(
            model_dir, voice_id, text, int(os.environ.get("NARA_THREADS", "1")))
        with wave.open(output_wav, "wb") as out:
            out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            out.writeframes((samples * 32767).astype(np.int16).tobytes())
    except Exception as ex:
        detail = str(ex).strip()[-800:]
        raise RuntimeError(f"Nara offline TTS မအောင်မြင်ပါ: {detail}") from ex
    if not os.path.isfile(output_wav) or os.path.getsize(output_wav) < 1000:
        raise RuntimeError("Nara offline TTS က audio ဖိုင်မထုတ်နိုင်ပါ")

# ======================================================================
# render
# ======================================================================
def detect_crop(src):
    r = subprocess.run(
        ["ffmpeg", "-ss", "1", "-i", src, "-t", "8", "-vf", "cropdetect=24:2:0",
         "-f", "null", "-"], capture_output=True, text=True)
    m = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", r.stderr)
    if not m:
        return None
    return tuple(int(x) for x in m[-1])

def prepare_video(src, dst, target_h, crop=True):
    target_h = int(target_h)
    if target_h <= 0:
        cap0 = cv2.VideoCapture(src)
        target_h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        cap0.release()
    target_h = target_h // 2 * 2
    vf = None
    if crop:
        c = detect_crop(src)
        cap = cv2.VideoCapture(src)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if c and c[1] < h * 0.95 and c[0] > 0 and c[1] > 0:
            vf = f"crop={c[0]}:{c[1]}:{c[2]}:{c[3]},scale=-2:{target_h}"
    if vf is None:
        vf = f"scale=-2:{target_h}"
    r = subprocess.run(["ffmpeg", "-y", "-i", src, "-vf", vf, "-an", "-c:v", "libx264",
                        "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p", dst],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("video prepare မအောင်မြင်ပါ\n" + r.stderr[-800:])
    cap = cv2.VideoCapture(dst)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return W, H

def render_final(src, audio, out, plan, total, s, subs, font_path, is_mm=True,
                 progress=None):
    cv2.setNumThreads(1)
    still = None
    if os.path.splitext(src)[1].lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        with Image.open(src) as im:
            still = np.ascontiguousarray(np.array(im.convert("RGB"))[:, :, ::-1])
        src_h, src_w = still.shape[:2]
        sfps, stotal = 30.0, 1
    else:
        cap = cv2.VideoCapture(src)
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stotal = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9
        cap.release()

    auto = detect_crop(src) if (s.crop and still is None) else None
    asp = s.aspect if s.aspect in ("9:16", "16:9") else "9:16"
    target_aspect = ASPECTS[asp]
    base_rect = resolve_crop(src_w, src_h, s, auto)
    render_rect = user_crop(base_rect, s)
    W, H = out_size(render_rect, s.height, asp)
    # rawvideo/yuv420p encoders require positive even dimensions. Keep the
    # invariant here even if a crop detector returns unusual dimensions.
    W = max(2, int(W) // 2 * 2)
    H = max(2, int(H) // 2 * 2)
    rect = zoom_rect(render_rect, s.zoom)
    # Fit any source ratio inside 9:16 and fill the unused area with blur.
    blur_bg = bool(abs((rect[2] / max(1, rect[3])) / target_aspect - 1.0) > 0.08)
    interp = cv2.INTER_AREA if H < rect[3] else cv2.INTER_LINEAR
    static_fr = (apply_view(still, rect, W, H, False, interp, blur_bg=blur_bg)
                 if still is not None else None)
    mirror_every = float(s.mirror_every)
    legacy_flip = bool(s.flip)
    seg_len = mirror_every if mirror_every > 0 else 0.0
    fps_out = int(s.fps)
    nfr = max(1, int(round(total * fps_out)))
    fs = max(16, int(_sub_base(W, H) * s.sub_size / 100))
    style = {"alpha": int(s.sub_alpha), "color": GOLD, "layout": "raqm",
             "box": bool(s.sub_box), "box_width": float(s.sub_box_width),
             "box_height": float(s.sub_box_height)}
    # Neon border intentionally disabled for output video.
    neon = None

    punch_on = bool(getattr(s, "punch", False)) and float(s.punch_every) > 0
    p_every = float(s.punch_every)
    p_hold = float(s.punch_hold)
    p_zoom = float(s.punch_zoom)

    def mirror_at(t):
        if mirror_every < 0:
            return False
        if mirror_every == 0:
            return legacy_flip
        return (int(t // mirror_every) % 2 == 0)

    cpu = os.cpu_count() or 2
    target_workers = int(s.render_workers) if int(s.render_workers) > 0 else min(cpu, 6)
    target_workers = max(1, target_workers)
    raw_edges = [int(round(nfr * i / target_workers)) for i in range(target_workers + 1)]
    # Split only by worker count; mirror changes are handled per frame below.
    edges = sorted(set(raw_edges))

    nw = len(edges) - 1
    # FIX: chunk အရေအတွက် (nw) က mirror_every ကြောင့် ရာနဲ့ချီနိုင်တယ်၊
    # တစ်ပြိုင်နက် run မယ့် worker ကို render_workers နဲ့ ကန့်သတ်မယ်
    conc = max(1, min(nw, target_workers))
    counts = [0] * nw
    per_threads = max(1, cpu // conc)
    wd = os.path.dirname(os.path.abspath(out))
    tag = uuid.uuid4().hex[:6]
    parts = [os.path.join(wd, f"_part{tag}_{i:03d}.mp4") for i in range(nw)]
    abort = threading.Event()

    def worker(pi):
        if abort.is_set():
            return
        j0, j1 = edges[pi], edges[pi + 1]
        cap_ = None if still is not None else cv2.VideoCapture(src)
        q = queue.Queue(maxsize=48)
        lstop = threading.Event()

        def put(x):
            while not lstop.is_set() and not abort.is_set():
                try:
                    q.put(x, timeout=0.5)
                    return True
                except queue.Full:
                    continue
            return False

        producer_error = []

        def producer():
            cur, last, last_m = -1, None, None
            ui = 0
            T0 = j0 / fps_out
            while ui < len(plan) - 1 and T0 >= plan[ui + 1][0]:
                ui += 1
            try:
                if static_fr is not None:
                    for _j in range(j0, j1):
                        if lstop.is_set() or abort.is_set():
                            return
                        if not put(static_fr.copy()):
                            return
                    return
                for j in range(j0, j1):
                    if lstop.is_set() or abort.is_set():
                        return
                    T = j / fps_out
                    while ui < len(plan) - 1 and T >= plan[ui + 1][0]:
                        ui += 1
                    cs, _d, s0, spd = plan[ui]
                    if punch_on:
                        Te, pz = punch_state(T, p_every, p_hold, p_zoom)
                        Te = max(Te, cs)      # freeze ဇာတ်ခန်းနယ်မကျော်စေ
                    else:
                        Te, pz = T, 1.0
                    idx = min(max(int((s0 + (Te - cs) * spd) * sfps + 0.5), 0), stotal - 1)
                    if idx > cur + 90 or idx < cur:
                        cap_.set(cv2.CAP_PROP_POS_FRAMES, idx)
                        cur = idx - 1
                    new = False
                    while cur < idx:
                        if not cap_.grab():
                            break
                        cur += 1
                        new = True
                    m = mirror_at(T)
                    if new:
                        ok, f = cap_.retrieve()
                        if ok:
                            last = apply_view(f, rect, W, H, m, interp, blur_bg=blur_bg)
                            last_m = m
                    if last is None:
                        raise RuntimeError(
                            f"source frame မဖတ်နိုင်ပါ (frame {idx}, chunk {pi})")
                    if m != last_m:
                        last = cv2.flip(last, 1)
                        last_m = m
                    out_fr = center_zoom(last, pz) if pz > 1.001 else last.copy()
                    if not put(out_fr):
                        return
            except BaseException as ex:
                producer_error.append(ex)
                abort.set()
            finally:
                while not lstop.is_set():
                    try:
                        q.put(None, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        log_path = parts[pi] + ".log"
        log_fh = open(log_path, "wb")
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{W}x{H}", "-r", str(fps_out), "-i", "-", "-an",
               "-c:v", "libx264", "-preset", s.preset, "-crf", str(int(s.crf)),
               "-tune", "zerolatency",
               "-x264-params", "ref=1:bframes=0:scenecut=0:rc-lookahead=10",
               "-pix_fmt", "yuv420p", "-threads", str(per_threads), parts[pi]]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=log_fh)
        th = threading.Thread(target=producer, daemon=True)
        th.start()
        t_start = j0 / fps_out
        k, cur_k, cur_ov, j = 0, -1, None, j0
        try:
            while True:
                try:
                    fr = q.get(timeout=0.5)
                except queue.Empty:
                    if abort.is_set():
                        break
                    continue
                if fr is None:
                    break
                t = j / fps_out
                # Apply the independently positioned blur patch before subtitles.
                fr = _apply_extra_blur(fr, s)
                if subs and font_path:
                    if j == j0:
                        while k < len(subs) and subs[k][1] < t_start:
                            k += 1
                    while k < len(subs) and subs[k][1] < t:
                        k += 1
                    if k < len(subs) and subs[k][0] <= t:
                        if cur_k != k:
                            cur_ov = build_overlay(subs[k][2], W, H, font_path, fs, s.sub_pos,
                                                   is_mm=is_mm, **style)
                            cur_k = k
                        if cur_ov:
                            pr = None
                            if s.sub_sweep:
                                pr = (t - subs[k][0]) / max(subs[k][1] - subs[k][0], 1e-3)
                            blend_overlay(fr, cur_ov, pr)
                proc.stdin.write(fr.data)
                j += 1
                counts[pi] = j - j0
        except BrokenPipeError:
            pass
        finally:
            lstop.set()
            try:
                while True:
                    q.get_nowait()
            except queue.Empty:
                pass
            th.join(timeout=5)
            if cap_ is not None:
                cap_.release()
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait()
            except Exception:
                pass
            log_fh.close()

        if abort.is_set() and producer_error:
            raise RuntimeError(f"render chunk {pi}: frame producer fail\n{producer_error[0]}")
        if abort.is_set():
            return
        if proc.returncode != 0 or j != j1:
            with open(log_path, "rb") as f:
                tail = f.read()[-1600:].decode("utf-8", "ignore")
            abort.set()
            reason = (f"frame count {j - j0}/{j1 - j0}\n"
                      if j != j1 else "")
            raise RuntimeError(f"render chunk {pi}: ffmpeg fail\n" + reason + tail)
        try:
            os.remove(log_path)
        except OSError:
            pass

    lst = os.path.join(wd, f"_parts{tag}.txt")
    try:
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(worker, i) for i in range(nw)]
            while not all(f.done() for f in futs):
                time.sleep(0.25)
                if progress:
                    progress(min(sum(counts) / nfr, 0.97) * 0.95, "Video render")
                if any(f.done() and f.exception() for f in futs):
                    abort.set()
            for f in futs:
                f.result()
        if abort.is_set():
            raise RuntimeError("render ရပ်သွားတယ် (chunk error)")
        if progress:
            progress(0.96, "Video + အသံ ပေါင်းနေတယ်")
        with open(lst, "w") as fh:
            for p_ in parts:
                fh.write(f"file '{p_}'\n")
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
             "-i", audio, "-map", "0:v", "-map", "1:a:0", "-c:v", "copy",
             "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
             "-t", f"{total:.3f}", out],
            capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("render: mux fail\n" + r.stderr[-800:])
    finally:
        for p_ in parts + [lst]:
            for f_ in (p_, p_ + ".log"):
                if os.path.exists(f_):
                    try:
                        os.remove(f_)
                    except OSError:
                        pass
    if progress:
        progress(1.0, "Video render")
    return out

# ---- automatic part labels
_LABEL_FONT = None

def _part_label_font():
    global _LABEL_FONT
    if _LABEL_FONT and os.path.exists(_LABEL_FONT):
        return _LABEL_FONT
    candidates = [
        os.environ.get("RECAP_LABEL_FONT", ""),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            _LABEL_FONT = path
            return path
    found = glob.glob("/usr/share/fonts/**/*Bold*.ttf", recursive=True)
    _LABEL_FONT = found[0] if found else ""
    return _LABEL_FONT

def add_part_label(src, out, part_no, x=50.0, y=16.0, size=7.0):
    """Add one configurable Part-N label to an already split file."""
    font = _part_label_font()
    if not font:
        raise RuntimeError("Part label အတွက် font မတွေ့ပါ")
    text = f"Part-{int(part_no)}"
    x, y = max(0.0, min(100.0, float(x))), max(0.0, min(100.0, float(y)))
    size = max(2.0, min(20.0, float(size)))
    vf = (
        "drawtext="
        f"fontfile='{font}':text='{text}':fontcolor=0xFFD43B:"
        f"bordercolor=black:borderw=4:fontsize=h*{size / 100.0:.4f}:"
        f"x=w*{x / 100.0:.4f}-text_w/2:y=h*{y / 100.0:.4f}"
    )
    sh(["ffmpeg", "-y", "-i", src, "-vf", vf,
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "27",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", out])
    return out


def add_full_part_labels(src, out, seg_min, x=50.0, y=16.0, size=7.0):
    """Create a full-length display copy with configurable Part-N labels."""
    font = _part_label_font()
    if not font:
        raise RuntimeError("Part label အတွက် font မတွေ့ပါ")
    total = probe_duration(src)
    plan = split_plan(total, float(seg_min) * 60.0)
    if len(plan) <= 1:
        return src
    x, y = max(0.0, min(100.0, float(x))), max(0.0, min(100.0, float(y)))
    size = max(2.0, min(20.0, float(size)))
    filters = []
    for i, (start, dur) in enumerate(plan, 1):
        end = start + dur
        filters.append(
            "drawtext="
            f"fontfile='{font}':text='Part-{i}':fontcolor=0xFFD43B:"
            f"bordercolor=black:borderw=4:fontsize=h*{size / 100.0:.4f}:"
            f"x=w*{x / 100.0:.4f}-text_w/2:y=h*{y / 100.0:.4f}:"
            f"enable='between(t,{start:.3f},{end:.3f})'"
        )
    sh(["ffmpeg", "-y", "-i", src, "-vf", ",".join(filters),
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "27",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", out])
    return out

# ---- splitter
def split_plan(total, seg_secs):
    total, seg = float(total), float(seg_secs)
    if seg <= 0 or total <= seg:
        return [(0.0, total)]
    n = max(1, int(total // seg))
    starts = [i * seg for i in range(n)]
    plan = []
    for i, st in enumerate(starts):
        end = total if i == n - 1 else starts[i + 1]
        plan.append((st, end - st))
    return plan

def split_video(src, out_prefix, seg_min=3.0, progress=None):
    total = probe_duration(src)
    plan = split_plan(total, float(seg_min) * 60.0)
    if len(plan) <= 1:
        return [src]
    outs, n = [], len(plan)
    for k, (st, dur) in enumerate(plan):
        out = f"{out_prefix}_part{k + 1:02d}.mp4"
        sh(["ffmpeg", "-y", "-ss", f"{st:.3f}", "-i", src, "-t", f"{dur:.3f}",
            "-c", "copy", "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart", out])
        outs.append(out)
        if progress:
            progress((k + 1) / n, f"အပိုင်းခွဲနေတယ် {k + 1}/{n}")
    return outs

# ---- preview
def _preview_clip(src, clip_path, height, crop):
    if os.path.exists(clip_path) and os.path.getsize(clip_path) > 1000:
        return clip_path
    raw = clip_path + "_raw.mp4"
    tmp = clip_path + "_tmp.mp4"
    try:
        for ss in (["-ss", "1"], []):
            subprocess.run(["ffmpeg", "-y", *ss, "-i", src, "-t", f"{PREVIEW_SECS + 0.5:.1f}",
                            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26",
                            "-pix_fmt", "yuv420p", raw],
                           capture_output=True, text=True)
            if os.path.exists(raw) and os.path.getsize(raw) > 1000:
                break
        if not os.path.exists(raw) or os.path.getsize(raw) <= 1000:
            raise RuntimeError("preview clip မရပါ")
        prepare_video(raw, tmp, height, crop)
        os.replace(tmp, clip_path)
    finally:
        for f in (raw, tmp):
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass
    return clip_path

_AUTO_CROP = {}


def _auto_crop(src):
    key = (src, os.path.getsize(src))
    if key not in _AUTO_CROP:
        _AUTO_CROP[key] = detect_crop(src)
    return _AUTO_CROP[key]


def _preview_frame_at(src, cache_dir, height, crop, t):
    cap = cv2.VideoCapture(src)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        idx = max(0, min(int(round(float(t) * fps)), n - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
    finally:
        cap.release()
    if not ok or fr is None:
        raise RuntimeError("preview frame မရပါ")
    if crop:
        c = _auto_crop(src)
        h = fr.shape[0]
        if c and c[1] < h * 0.95 and c[0] > 0 and c[1] > 0:
            cw, ch, cx, cy = c
            fr = fr[cy:cy + ch, cx:cx + cw]
    return fr

def make_preview_frame(src, out_png, s, text, font_path, is_mm=True, t=0.0,
                       show_part_label=True):
    cache_dir = os.path.dirname(os.path.abspath(out_png))
    t = max(0.0, min(float(t), max(0.0, probe_duration(src) - 0.1)))
    base = _preview_frame_at(src, cache_dir, s.height or 720, s.crop, t)
    src_h, src_w = base.shape[:2]
    mirror = s.mirror_phase(t)
    rect = user_crop((0, 0, src_w, src_h), s)
    asp = s.aspect if s.aspect in ("9:16", "16:9") else "9:16"
    target_aspect = ASPECTS[asp]
    W, H = out_size(rect, s.height, asp)
    # Preview should use the same 9:16 fit layout as the final render:
    # keep the source fully visible and fill the upper/lower empty area with blur.
    blur_bg = bool(abs((rect[2] / max(1, rect[3])) / target_aspect - 1.0) > 0.08)
    fr = apply_view(base, rect, W, H, mirror, blur_bg=blur_bg)
    fr = zoom_flip(fr, s.zoom, False)
    fr = _apply_extra_blur(fr, s)
    # Preview marker: match the final Part-N label style exactly:
    # gold text with a black outline, centered in the upper blur area.
    label = "Part-1" if show_part_label else ""
    label_scale = max(1.0, H / 420.0)
    label_th = max(2, int(round(H / 320.0)))
    if label:
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                       label_scale, label_th)
        lx = max(0, (W - tw) // 2)
        ly = max(th + bl + 2, int(H * 0.16))
        cv2.putText(fr, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    label_scale, (0, 0, 0), label_th + max(3, label_th // 2),
                    cv2.LINE_AA)
        cv2.putText(fr, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    label_scale, (40, 214, 255), label_th, cv2.LINE_AA)
    # Match final video subtitle: same glass box, gold Burmese text, and outline.
    if font_path and s.sub:
        preview_text = text or "စာတန်းထိုး နမူနာ စာသား ဖြစ်ပါတယ်။"
        ov = build_overlay(preview_text, W, H, font_path,
                           max(16, int(_sub_base(W, H) * s.sub_size / 100)),
                           s.sub_pos, alpha=int(s.sub_alpha), color=GOLD,
                           is_mm=is_mm, box=bool(s.sub_box), box_width=s.sub_box_width, box_height=s.sub_box_height)
        if ov:
            blend_overlay(fr, ov, ((t % 4.0) / 4.0) if s.sub_sweep else None)
    cv2.imwrite(out_png, fr)
    return out_png

# ======================================================================
# project
# ======================================================================
class Project:
    FILE = "project.json"

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.data = {"source": "", "vdur": 0.0, "units": [], "timings": {}, "settings": {}}

    @property
    def video(self):
        return os.path.join(self.path, "src.mp4")

    @property
    def prompt_file(self):
        return os.path.join(self.path, "prompt.txt")

    @property
    def translated_file(self):
        return os.path.join(self.path, "translated.txt")

    @property
    def final(self):
        return os.path.join(self.path, "final.mp4")

    @property
    def units(self):
        return self.data["units"]

    @property
    def settings(self):
        return Settings.from_dict(self.data.get("settings"))

    @classmethod
    def create(cls, path):
        os.makedirs(os.path.abspath(path), exist_ok=True)
        if os.path.exists(os.path.join(os.path.abspath(path), cls.FILE)):
            return cls.load(path)
        p = cls(path)
        p.save()
        return p

    @classmethod
    def load(cls, path):
        p = cls(path)
        f = os.path.join(p.path, cls.FILE)
        if not os.path.exists(f):
            raise FileNotFoundError(f"Project မတွေ့ပါ: {p.path}")
        with open(f, encoding="utf-8") as fh:
            p.data.update(json.load(fh))
        return p

    def save(self):
        tmp = os.path.join(self.path, self.FILE + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(self.path, self.FILE))

    def update_settings(self, s):
        self.data["settings"] = s.to_dict()

# ======================================================================
# pipeline
# ======================================================================
def init_project(path, source, height=0, cookies_file=None, progress=None):
    proj = Project.create(path)
    if os.path.exists(proj.video) and proj.data.get("source") == source:
        log("• video ရှိပြီးသား၊ ပြန်မဆွဲတော့ဘူး")
    else:
        fetch_video(source, proj.video, height, progress, cookies_file)
    proj.data["source"] = source
    proj.save()
    return proj

def run_transcribe(proj, model="base", src_lang="auto", fast=True, max_min=0, lang="my",
                   progress=None):
    t0 = time.time()
    units, vdur, info = transcribe_video(proj.video, proj.path, model, src_lang, fast,
                                         max_min, progress)
    proj.data["units"] = units
    proj.data["vdur"] = vdur
    proj.data["timings"]["transcribe"] = time.time() - t0
    proj.data["info"] = info
    s = proj.settings
    s.lang = lang
    proj.update_settings(s)
    proj.save()
    write_prompt(proj, lang)
    return info

def write_prompt(proj, lang):
    with open(proj.prompt_file, "w", encoding="utf-8") as f:
        f.write(build_prompt(proj.units, lang))
    for k, c in enumerate(build_prompt_chunks(proj.units, lang)):
        with open(os.path.join(proj.path, f"prompt_part{k + 1:02d}.txt"), "w", encoding="utf-8") as f:
            f.write(c["text"])
    return proj.prompt_file

def apply_translation(proj, text, lang):
    units = proj.units
    got = parse_numbered(text, len(units))
    for i, t in got.items():
        units[i]["my"] = clean_text(t, lang)
    missing = [i for i in range(len(units)) if not units[i]["my"]]
    proj.save()
    return len(got), missing

def _nara_tempo_filter(rate):
    """Map Edge-style percentage rate to FFmpeg atempo speed.

    Edge rate +45% becomes 1.45x, and -50% becomes 0.50x.
    The settings validator already limits rate to -50..100.
    """
    speed = max(0.5, min(2.0, 1.0 + (float(rate) / 100.0)))
    return f"atempo={speed:.4f}"


def _synthesize(proj, my_list, s, progress, proxy):
    wd = proj.path
    n = len(my_list)
    voice = s.resolved_voice()
    trim_filter = getattr(s, "trim_filter", LANG_CONF[s.lang].get("trim", TRIM))
    backend = ("clone" if str(getattr(s, "tts_engine", "Edge TTS")).startswith("Voice Clone")
               else "nara" if voice.startswith("nara:") else "edge")
    ref_path = getattr(s, "vox_ref_audio", None) if backend == "clone" else None
    tau = float(getattr(s, "clone_tau", 0.7))
    clone_voice = voice.split(":", 1)[1] if voice.startswith("nara:") else "shoon"
    if backend == "clone":
        if s.lang != "my":
            raise RuntimeError("Voice Clone က မြန်မာစာအတွက်သာ ရပါတယ်")
        if not ref_path or not os.path.isfile(ref_path):
            raise RuntimeError("Reference audio (၅–၁၀ စက္ကန့်) တင်ပါ")
    ref_sig = "noref"
    if ref_path and os.path.isfile(ref_path):
        st = os.stat(ref_path)
        ref_sig = f"{st.st_size}:{st.st_mtime_ns}:{tau}"
    sig_base = f"{backend}|{voice}|{s.rate_str()}|{ref_sig}|{trim_filter}"

    def do_line(i):
        wav = os.path.join(wd, f"a{i:04d}.wav")
        keyf = os.path.join(wd, f"a{i:04d}.key")
        tts_text = my_list[i]
        key = hashlib.md5(f"{sig_base}|{tts_text}".encode()).hexdigest()
        if os.path.exists(wav) and os.path.exists(keyf):
            try:
                with open(keyf) as kf:
                    if kf.read().strip() == key:
                        return i, wav_dur(wav)
            except Exception:
                pass
        raw_audio = os.path.join(wd, f"a{i:04d}_raw.{'wav' if backend in ('nara', 'clone') else 'mp3'}")
        if backend == "clone":
            tts_clone_onnx(tts_text, ref_path, raw_audio, tau, clone_voice)
        else:
            for attempt in range(4):
                try:
                    if backend == "nara":
                        tts_nara(tts_text, voice, raw_audio)
                    else:
                        tts_edge(tts_text, voice, s.rate_str(), raw_audio, proxy)
                    break
                except Exception as ex:
                    if attempt == 3:
                        raise RuntimeError(f"{backend} TTS မအောင်မြင်ပါ (#{i}): {ex}\n{tts_text}")
                    time.sleep(1.5)
        # Edge TTS applies rate inside the synthesizer. Nara and ONNX clone do not,
        # so apply the same percentage as an FFmpeg tempo filter afterward.
        audio_filter = trim_filter
        if backend in ("nara", "clone"):
            audio_filter = _nara_tempo_filter(s.resolved_rate()) + "," + trim_filter
        sh(["ffmpeg", "-y", "-i", raw_audio, "-af", audio_filter,
            "-ar", "44100", "-ac", "1", wav])
        with open(keyf, "w") as kf:
            kf.write(key)
        return i, wav_dur(wav)

    durs = [0.0] * n
    done = 0
    progress(0.0, f"အသံ ထုတ်နေတယ် 0/{n}")
    if backend == "nara":
        try:
            cpu = len(os.sched_getaffinity(0))
        except Exception:
            cpu = os.cpu_count() or 4
        workers = max(1, min(int(os.environ.get("NARA_WORKERS", 10)), n))
    elif backend == "clone":
        workers = max(1, min(int(os.environ.get("NARA_WORKERS", 10)), n))
    else:
        workers = max(1, s.tts_workers)
    if backend in ("nara", "clone") and (
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working")
    ):
        # Local ONNX synthesis is CPU-bound; avoid launching more workers than cores.
        try:
            kaggle_cpu_limit = len(os.sched_getaffinity(0))
        except Exception:
            kaggle_cpu_limit = os.cpu_count() or 2
        workers = min(workers, max(1, kaggle_cpu_limit))
    if backend == "clone":
        # Initialize shared ONNX sessions and cache reference/source embeddings once
        # before workers start, avoiding simultaneous first-use model loading.
        import clone_onnx
        clone_onnx.sessions()
        clone_onnx.enroll_cached(ref_path)
        clone_onnx._source_tone(lambda text: _nara_samples(text, clone_voice), clone_voice)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(do_line, i) for i in range(n)]
        try:
            for fu in as_completed(futs):
                i_, d_ = fu.result()
                durs[i_] = d_
                done += 1
                progress(done / n, f"အသံ ထုတ်နေတယ် {done}/{n}")
        except BaseException:
            for f_ in futs:
                f_.cancel()
            raise
    return durs

def _concat_audio(wd, n):
    lst = os.path.join(wd, "alist.txt")
    with open(lst, "w") as f:
        for i in range(n):
            f.write(f"file '{os.path.join(wd, f'a{i:04d}.wav')}'\n")
    allwav = os.path.join(wd, "all.wav")
    sh(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", allwav])
    return allwav

_AFMT = "aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo"

def _bg_gain_db(path, target):
    """Static gain that brings the separated background to `target` LUFS."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path,
                        "-af", "ebur128", "-f", "null", "-"],
                       capture_output=True, text=True)
    hits = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
    level = float(hits[-1]) if hits else -70.0
    if level <= -60.0:
        log("⚠️ ဒီ video မှာ background အသံ မရှိသလောက်ပါပဲ")
        return 0.0
    return max(-20.0, min(20.0, target - level))

def mix_audio(voice, wd, s, total):
    out = os.path.join(wd, "mix.wav")
    gain = f"loudnorm=I={s.loud_lufs:g}:TP=-1.5:LRA=11,volume={s.voice_db:g}dB"
    bgm = s.bgm if (s.bgm and os.path.isfile(s.bgm)) else ""
    if s.bgm and not bgm:
        log(f"⚠️ BGM ဖိုင် မတွေ့ပါ: {s.bgm} — BGM မပါဘဲ ဆက်သွားမယ်")
    if not bgm:
        fc = f"[0:a]{_AFMT},{gain},alimiter=limit=0.97[o]"
        sh(["ffmpeg", "-y", "-i", voice, "-filter_complex", fc, "-map", "[o]",
            "-t", f"{total:.3f}", "-ar", "44100", "-c:a", "pcm_s16le", out])
        return out
    if s.bg_original:
        # Level the source background under the narration, and duck it only lightly.
        gain_db = _bg_gain_db(bgm, s.loud_lufs - 10.0)
        vol = f"volume={gain_db:.2f}dB,volume={s.bg_vol:g}"
        duck_opts = "threshold=0.1:ratio=2:attack=30:release=400"
    else:
        vol = f"volume={s.bgm_vol:g}"
        duck_opts = "threshold=0.02:ratio=10:attack=30:release=600"
    bg = f"[1:a]{_AFMT},{vol},atrim=0:{total:.3f}[bg]"

    # Normalize the voice in its own pass. Running loudnorm in the same graph as
    # sidechaincompress drops its look-ahead buffer (the last ~3 s of narration).
    voice_norm = os.path.join(wd, "voice_norm.wav")
    sh(["ffmpeg", "-y", "-i", voice, "-af", f"{_AFMT},{gain},aresample=44100",
        "-ar", "44100", "-c:a", "pcm_s16le", voice_norm])

    def graph(mix_opts, tail):
        if s.duck:
            return (f"[0:a]{_AFMT},asplit=2[v][sc];{bg};"
                    f"[bg][sc]sidechaincompress={duck_opts}[d];"
                    f"[v][d]amix=inputs=2:duration=first:dropout_transition=0{mix_opts}{tail}[o]")
        return (f"[0:a]{_AFMT}[v];{bg};"
                f"[v][bg]amix=inputs=2:duration=first:dropout_transition=0{mix_opts}{tail}[o]")

    def run(fc):
        sh(["ffmpeg", "-y", "-i", voice_norm, "-stream_loop", "-1", "-i", bgm,
            "-filter_complex", fc, "-map", "[o]", "-t", f"{total:.3f}",
            "-ar", "44100", "-c:a", "pcm_s16le", out])

    try:
        run(graph(":normalize=0", ",alimiter=limit=0.97"))
    except RuntimeError:
        run(graph("", ",volume=2,alimiter=limit=0.97"))
    return out

def _build_plan(units, durs, vdur, max_speed):
    n = len(units)
    bounds = [0.0] + [(units[i]["end"] + units[i + 1]["start"]) / 2
                      for i in range(n - 1)] + [vdur]
    plan, cum = [], 0.0
    for i in range(n):
        s_, e_ = bounds[i], bounds[i + 1]
        w = max(e_ - s_, 0.2)
        d = max(durs[i], 0.05)
        w_use = d * max_speed if w / d > max_speed else w
        plan.append((cum, d, s_, w_use / d))
        cum += d
    return plan, cum

def _build_subs(my_list, durs, lang):
    subs, t0 = [], 0.0
    for i, text in enumerate(my_list):
        parts = split_for_sub(text, lang=lang)
        tot = sum(len(p) for p in parts) or 1
        cur = t0
        for p in parts:
            dd = durs[i] * len(p) / tot
            subs.append((cur, cur + dd, p))
            cur += dd
        t0 += durs[i]
    return subs

def render_subtitles_original(proj, s, texts, progress=None, audio_path=None, cue_timings=None):
    """Burn translated subtitles onto the original video (parallel, cached overlays)."""
    import bisect
    progress = progress or Progress()
    src = proj.video
    out = os.path.join(proj.path, "subtitle_voice.mp4" if audio_path
                       else "subtitle_only.mp4")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("မူရင်း video ကို ဖွင့်မရပါ")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2 * 2
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2 * 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1)
    cap.release()
    font = find_font(s.lang, s.font)
    if not font:
        raise RuntimeError("မြန်မာစာတန်းအတွက် font မတွေ့ပါ")

    segs = []
    for i, (u, text) in enumerate(zip(proj.units, texts)):
        pieces = split_for_sub(text, mc=26, lang=s.lang) or [text]
        tot = sum(len(x) for x in pieces) or 1
        if cue_timings and i < len(cue_timings) and cue_timings[i] is not None:
            cur, cue_end = cue_timings[i]
            cur = float(cur)
            dur = max(0.05, float(cue_end) - cur)
        else:
            cur = float(u["start"]) + SUBTITLE_START_DELAY
            cue_end = float(u["end"]) - SUBTITLE_END_TRIM
            dur = max(0.3, cue_end - cur)
        for piece in pieces:
            d = dur * len(piece) / tot
            segs.append((cur, cur + d, piece))
            cur += d
    segs.sort(key=lambda x: x[0])
    starts = [x[0] for x in segs]

    fs = max(16, int(W * s.sub_size / 100))
    is_mm = LANG_CONF[s.lang]["is_mm"]

    cpu = os.cpu_count() or 2
    nw = int(os.environ.get("SUB_WORKERS", min(cpu, 4)))
    nw = max(1, min(nw, total_frames // 150 or 1))
    edges = [int(round(total_frames * i / nw)) for i in range(nw + 1)]
    per_threads = max(1, cpu // nw)
    tag = uuid.uuid4().hex[:6]
    parts = [os.path.join(proj.path, f"_sub{tag}_{i:03d}.mp4") for i in range(nw)]
    counts = [0] * nw
    abort = threading.Event()

    def worker(pi):
        j0, j1 = edges[pi], edges[pi + 1]
        c = cv2.VideoCapture(src)
        if not c.isOpened():
            raise RuntimeError(f"source video မဖွင့်နိုင်ပါ (chunk {pi})")
        pending = None
        if j0 > 0:
            c.set(cv2.CAP_PROP_POS_FRAMES, j0)
            ok, pending = c.read()
            if not ok or pending is None:
                # Some phone/streaming MP4 files report a frame index that OpenCV
                # cannot seek to accurately. Reopen and decode forward instead.
                c.release()
                c = cv2.VideoCapture(src)
                if not c.isOpened():
                    raise RuntimeError(f"source video ကို ပြန်ဖွင့်မရပါ (chunk {pi})")
                for _ in range(j0):
                    if not c.grab():
                        break
                ok, pending = c.read()
                if not ok or pending is None:
                    c.release()
                    raise RuntimeError(
                        f"frame မဖတ်နိုင်ပါ (chunk {pi}, frame {j0}; "
                        "OpenCV seek နဲ့ sequential decode နှစ်မျိုးလုံး မအောင်မြင်ပါ။ "
                        "Video ကို MP4/H.264 အဖြစ် ပြန်တင်ပြီး စမ်းပါ)"
                    )
        log_fh = open(parts[pi] + ".log", "wb")
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
               "-r", f"{fps:.6f}", "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-threads", str(per_threads), parts[pi]]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=log_fh)
        last, cur_k, cur_ov = None, -1, None
        try:
            for j in range(j0, j1):
                if abort.is_set():
                    return
                if pending is not None:
                    ok, fr = True, pending
                    pending = None
                else:
                    ok, fr = c.read()
                if ok:
                    if fr.shape[0] != H or fr.shape[1] != W:
                        fr = np.ascontiguousarray(fr[:H, :W])
                else:
                    if last is None:
                        raise RuntimeError(
                            f"frame မဖတ်နိုင်ပါ (chunk {pi}, frame {j}); "
                            "video decode မအောင်မြင်ပါ။ MP4/H.264 အဖြစ် ပြန်တင်ပြီး စမ်းပါ"
                        )
                    fr = last
                t = j / fps
                fr = _apply_extra_blur(fr, s)
                k = bisect.bisect_right(starts, t) - 1
                if k >= 0 and t < segs[k][1] and segs[k][2].strip():
                    if k != cur_k:
                        cur_ov = build_overlay(segs[k][2], W, H, font, fs, s.sub_pos,
                                               alpha=int(s.sub_alpha), color=GOLD,
                                               is_mm=is_mm, box=bool(s.sub_box), box_width=s.sub_box_width, box_height=s.sub_box_height)
                        cur_k = k
                    if cur_ov:
                        blend_overlay(fr, cur_ov, None)
                proc.stdin.write(fr.data)
                last = fr
                counts[pi] += 1
        except BrokenPipeError:
            pass
        except BaseException:
            abort.set()
            raise
        finally:
            c.release()
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait()
            log_fh.close()
        if proc.returncode != 0:
            with open(parts[pi] + ".log", "rb") as f:
                tail = f.read()[-1200:].decode("utf-8", "ignore")
            abort.set()
            raise RuntimeError(f"subtitle chunk {pi} fail\n{tail}")

    lst = os.path.join(proj.path, f"_subparts{tag}.txt")
    try:
        with ThreadPoolExecutor(max_workers=nw) as pool:
            futs = [pool.submit(worker, i) for i in range(nw)]
            while not all(f.done() for f in futs):
                time.sleep(0.25)
                progress(min(sum(counts) / total_frames, 0.95) * 0.95,
                         f"မြန်မာစာတန်းထိုးနေတယ် {sum(counts)}/{total_frames}")
            for f in futs:
                f.result()
        progress(0.96, "Video + အသံ ပေါင်းနေတယ်")
        with open(lst, "w") as fh:
            for p_ in parts:
                fh.write(f"file '{p_}'\n")
        if audio_path and os.path.isfile(audio_path):
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                   "-i", lst, "-i", audio_path, "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                   "-ac", "2", "-t", f"{proj.data['vdur']:.3f}",
                   "-movflags", "+faststart", out]
        else:
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                   "-i", lst, "-i", src, "-map", "0:v:0", "-map", "1:a:0?",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest",
                   "-movflags", "+faststart", out]
        sh(cmd)
    finally:
        for p_ in parts + [lst]:
            for f_ in (p_, p_ + ".log"):
                if os.path.exists(f_):
                    try:
                        os.remove(f_)
                    except OSError:
                        pass
    progress(1.0, "မြန်မာစာတန်းပြီးပြီ" if not audio_path
             else "မြန်မာစာတန်း + အသံပြီးပြီ")
    return {"final": out, "new_dur": proj.data["vdur"], "old_dur": proj.data["vdur"],
            "timings": {"subtitle_only": not bool(audio_path),
                        "subtitle_voice": bool(audio_path)}}


def render_subtitles_voice_original(proj, s, texts, proxy=None, progress=None):
    """Keep original visuals, burn Burmese subtitles, and replace audio with timed TTS."""
    progress = progress or Progress()
    my_list = [clean_text(t, "my") for t in texts]
    if not my_list or any(not t.strip() for t in my_list):
        raise RuntimeError("မြန်မာစာသား မပြည့်သေးပါ")
    old_lang = s.lang
    s.lang = "my"
    # Generate each line with the selected Edge/Nara Burmese voice.
    _synthesize(proj, my_list, s, progress.sub(0.0, 0.55), proxy)
    vdur = float(proj.data["vdur"])
    sr = 44100
    cursor = 0
    placed = []
    cue_timings = [None] * len(proj.units)
    for i, u in enumerate(proj.units):
        wav = os.path.join(proj.path, f"a{i:04d}.wav")
        if not os.path.isfile(wav):
            continue
        start = max(0.0, float(u["start"]))
        next_start = (float(proj.units[i + 1]["start"])
                      if i + 1 < len(proj.units) else vdur)
        slot = max(0.3, min(vdur, next_start) - start - 0.05)
        duration = wav_dur(wav)
        if duration > slot * 1.02:
            tempo = min(2.0, duration / slot)
            fit = os.path.join(proj.path, f"a{i:04d}_fit.wav")
            sh(["ffmpeg", "-y", "-loglevel", "error", "-i", wav,
                "-af", f"atempo={tempo:.4f}", "-ar", str(sr), "-ac", "1", fit])
            wav = fit
        with wave.open(wav) as wf:
            data = np.frombuffer(wf.readframes(wf.getnframes()),
                                 dtype=np.int16).astype(np.float32) / 32768.0
        if data.size == 0:
            continue
        pos = max(int(start * sr), cursor)
        placed.append((pos, data))
        cue_timings[i] = (pos / sr, (pos + data.size) / sr)
        cursor = pos + data.size
    if not placed:
        s.lang = old_lang
        raise RuntimeError("TTS audio မထွက်ပါ")
    buf = np.zeros(max(int(vdur * sr), cursor) + sr, dtype=np.float32)
    for pos, data in placed:
        buf[pos:pos + data.size] = data
    raw_mix = os.path.join(proj.path, "burmese_voice_raw.wav")
    with wave.open(raw_mix, "wb") as out_wf:
        out_wf.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        out_wf.writeframes((np.clip(buf, -1, 1) * 32767).astype(np.int16).tobytes())
    voice_audio = os.path.join(proj.path, "burmese_voice_original.wav")
    sh(["ffmpeg", "-y", "-i", raw_mix,
        "-af", f"loudnorm=I={s.loud_lufs:g}:TP=-1.5:LRA=11,"
               f"volume={s.voice_db:g}dB,alimiter=limit=0.97,apad",
        "-t", f"{vdur:.3f}", "-ar", "44100", "-ac", "2",
        "-c:a", "pcm_s16le", voice_audio])
    if s.bg_original:
        progress(0.56, "Demucs နဲ့ မူရင်းလူသံဖယ်ပြီး background ခွဲနေတယ်...")
        bg = separate_background(proj)
        # Mix voice-over with the separated original instrumental, without shifting
        # either track away from the original video's timeline.
        mix_s = replace(s, bgm=bg, bg_original=True)
        voice_audio = mix_audio(voice_audio, proj.path, mix_s, vdur)
    progress(0.58, "မြန်မာအသံနဲ့ စာတန်းပေါင်းနေတယ်...")
    result = render_subtitles_original(proj, s, my_list,
                                       progress=progress.sub(0.58, 1.0),
                                       audio_path=voice_audio,
                                       cue_timings=cue_timings)
    s.lang = old_lang
    return result

def run_revenge(pdir, media, script, s, proxy=None, progress=None):
    """Render an image/video with an English script, Edge TTS, and subtitles."""
    progress = progress or Progress()
    os.makedirs(pdir, exist_ok=True)
    s.lang = "en"
    s.trim_filter = "anull"  # Preserve pauses in Revenge Eng; do not remove silence.
    s.crop, s.flip, s.mirror_every = False, False, -1.0
    s.zoom, s.punch, s.neon = 1.0, False, False

    # Split the script into readable units for speech synthesis.
    t = script.replace("\r", "\n")
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u2014", ", "), ("\u2013", "-"), ("\u2026", "..."),
                 (";", ","), (":", ",")):
        t = t.replace(a, b)
    t = re.sub(r"\s+", " ", t).strip()
    sents = [clean_text(x, "en") for x in re.split(LANG_CONF["en"]["sentence_end"], t)]
    sents = [x for x in sents if x]
    units, buf = [], ""
    for x in sents:
        buf = (buf + " " + x).strip()
        if len(buf) >= 40:
            units.append(buf)
            buf = ""
    if buf:
        if units:
            units[-1] += " " + buf
        else:
            units.append(buf)
    if not units:
        raise RuntimeError("No readable English text found in the script")

    proj = Project.create(pdir)
    durs = _synthesize(proj, units, s, progress.sub(0.0, 0.3), proxy)
    allwav = _concat_audio(pdir, len(units))
    total = float(sum(durs))
    mixed = mix_audio(allwav, pdir, s, total)

    ext = os.path.splitext(media)[1].lower()
    is_img = ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    base = os.path.join(pdir, "rev_src.mp4")
    if is_img:
        base = media
    else:
        vf = ("scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease:"
              "force_divisible_by=2")
        sh(["ffmpeg", "-y", "-stream_loop", "-1", "-i", media, "-t", f"{total:.3f}",
            "-vf", vf, "-r", str(int(s.fps)), "-an", "-c:v", "libx264",
            "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p", base])

    font = find_font("en", s.font) if s.sub else ""
    if s.sub and not font:
        raise RuntimeError("English font not found (install DejaVuSans / Liberation)")
    subs = _build_subs(units, durs, "en") if (s.sub and font) else []
    plan = [(0.0, total, 0.0, 1.0)]
    out = os.path.join(pdir, f"revenge_{int(time.time())}.mp4")
    render_final(base, mixed, out, plan, total, s, subs, font, is_mm=False,
                 progress=progress.sub(0.3, 1.0))
    return {"final": out, "dur": total, "lines": len(units)}


def separate_background(proj):
    """Use Demucs to separate the source video's non-vocal audio track."""
    out = os.path.join(proj.path, "bg_novocals.wav")
    if os.path.isfile(out) and os.path.getsize(out) > 10000:
        return out
    src_wav = os.path.join(proj.path, "orig_stereo.wav")
    sh(["ffmpeg", "-y", "-loglevel", "error", "-i", proj.video, "-vn",
        "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", src_wav])
    dm_out = os.path.join(proj.path, "_demucs")
    cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals",
           "-n", "htdemucs", "-o", dm_out, src_wav]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        detail = r.stderr[-800:] or r.stdout[-800:]
        raise RuntimeError("Demucs မအောင်မြင်ပါ။ demucs ကို install လုပ်ထားကြောင်း စစ်ပါ။\n" + detail)
    hits = glob.glob(os.path.join(dm_out, "**", "no_vocals.wav"), recursive=True)
    if not hits:
        raise RuntimeError("Demucs output ထဲမှာ no_vocals.wav မတွေ့ပါ")
    shutil.copy2(hits[0], out)
    shutil.rmtree(dm_out, ignore_errors=True)
    return out


def build_synced_bg(bg, plan, total, wd):
    """Trim and time-stretch background segments to match smart-sync video plan."""
    if not plan:
        raise RuntimeError("Background sync အတွက် render plan မရှိပါ")
    chains, labels = [], []
    for i, (_cum, duration, start, speed) in enumerate(plan):
        speed = max(0.5, min(2.0, float(speed)))
        src_len = duration * speed
        chains.append(
            f"[0:a]atrim=start={start:.3f}:end={start + src_len:.3f},asetpts=PTS-STARTPTS,"
            f"atempo={speed:.4f},apad=whole_dur={duration:.3f},atrim=0:{duration:.3f},"
            f"asetpts=PTS-STARTPTS[s{i}]")
        labels.append(f"[s{i}]")
    graph = ";".join(chains) + ";" + "".join(labels) + f"concat=n={len(plan)}:v=0:a=1[o]"
    script = os.path.join(wd, "bg_graph.txt")
    with open(script, "w", encoding="utf-8") as f:
        f.write(graph)
    out = os.path.join(wd, "bg_synced.wav")
    sh(["ffmpeg", "-y", "-loglevel", "error", "-i", bg,
        "-filter_complex_script", script, "-map", "[o]", "-t", f"{total:.3f}",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", out])
    return out


def run_render(proj, s, proxy=None, progress=None):
    progress = progress or Progress()
    lang = s.lang
    conf = LANG_CONF[lang]
    units = proj.units
    if not units:
        raise RuntimeError("units မရှိသေးပါ")
    my_list = [clean_text(u["my"], lang) for u in units]
    empty = [i for i, t in enumerate(my_list) if not t.strip()]
    if empty:
        raise RuntimeError(f"စာသား မဖြည့်ရသေးတဲ့ စာကြောင်း: {empty[:20]}")
    font = ""
    if s.sub:
        font = find_font(lang, s.font)
        if not font:
            log(f"⚠️ {conf['label']} font မတွေ့ပါ — စာတန်းမပါဘဲ render လုပ်မယ်")
        elif conf["is_mm"] and not has_raqm():
            log("⚠️ libraqm မရှိလို့ မြန်မာစာ ပုံစံ မမှန်နိုင်ပါ")
    T = {}
    t_all = time.time()
    t_a = time.time()
    durs = _synthesize(proj, my_list, s, progress.sub(0.0, 0.3), proxy)
    T["TTS"] = time.time() - t_a
    t_a = time.time()
    allwav = _concat_audio(proj.path, len(units))
    T["audio concat"] = time.time() - t_a
    vdur = proj.data["vdur"]
    plan, total = _build_plan(units, durs, vdur, s.max_speed)
    subs = _build_subs(my_list, durs, lang) if (s.sub and font) else []
    t_a = time.time()
    mix_s = s
    if s.bg_original:
        bg = separate_background(proj)
        # Use a copy so the temporary track is not saved into the project settings.
        mix_s = replace(s, bgm=build_synced_bg(bg, plan, total, proj.path))
    mixed = mix_audio(allwav, proj.path, mix_s, total)
    T["audio mix"] = time.time() - t_a
    t_a = time.time()
    render_final(proj.video, mixed, proj.final, plan, total, s, subs, font,
                 is_mm=conf["is_mm"], progress=progress.sub(0.3, 1.0))
    T["render"] = time.time() - t_a
    T["total (stage 2)"] = time.time() - t_all
    proj.data["timings"].update({f"stage2 {k}": v for k, v in T.items()})
    proj.update_settings(s)
    proj.save()
    return {"final": proj.final, "new_dur": total, "old_dur": vdur, "timings": T}

# ======================================================================
# cli
# ======================================================================
SUP = argparse.SUPPRESS

def add_style_args(p):
    g = p.add_argument_group("voice / language")
    g.add_argument("--lang", type=resolve_lang, default=SUP, help="my | de | en | es | ja")
    g.add_argument("--voice", default=SUP)
    g.add_argument("--rate", type=int, default=SUP)
    g.add_argument("--workers", dest="tts_workers", type=int, default=SUP)
    g = p.add_argument_group("audio mix")
    g.add_argument("--loud", dest="loud_lufs", type=float, default=SUP)
    g.add_argument("--voice-db", type=float, default=SUP)
    g.add_argument("--bgm", default=SUP)
    g.add_argument("--bgm-vol", type=float, default=SUP)
    g.add_argument("--no-duck", dest="duck", action="store_false", default=SUP)
    g = p.add_argument_group("video")
    g.add_argument("--height", type=int, choices=[0, 360, 480, 720, 1080], default=SUP)
    g.add_argument("--aspect", choices=["9:16", "16:9", "1:1", "free"], default=SUP)
    g.add_argument("--fps", type=int, choices=[20, 24, 25, 30], default=SUP)
    g.add_argument("--preset", choices=["ultrafast", "superfast", "veryfast"], default=SUP)
    g.add_argument("--max-speed", type=float, default=SUP)
    g.add_argument("--zoom", type=float, default=SUP)
    g.add_argument("--render-workers", type=int, default=SUP)
    g.add_argument("--mirror-every", type=float, default=SUP,
                   help="Mirror ကို ဘယ်နှစ်စက္ကန့်တစ်ခါ လှန်မလဲ · 0 = အမြဲ · -1 = မလုပ်ဘူး (default 5)")
    g.add_argument("--no-flip", dest="flip", action="store_false", default=SUP)
    g.add_argument("--no-crop", dest="crop", action="store_false", default=SUP)
    g.add_argument("--split", dest="split_min", type=float, default=SUP)
    g.add_argument("--no-split", dest="split", action="store_false", default=SUP)
    g = p.add_argument_group("subtitles / neon")
    g.add_argument("--no-sub", dest="sub", action="store_false", default=SUP)
    g.add_argument("--no-sweep", dest="sub_sweep", action="store_false", default=SUP)
    g.add_argument("--sub-size", type=float, default=SUP)
    g.add_argument("--sub-pos", type=int, default=SUP)
    g.add_argument("--font", default=SUP)
    g.add_argument("--no-neon", dest="neon", action="store_false", default=SUP)
    g.add_argument("--neon-th", type=int, default=SUP)
    g.add_argument("--neon-speed", type=float, default=SUP)
    g = p.add_argument_group("punch zoom")
    g.add_argument("--no-punch", dest="punch", action="store_false", default=SUP)
    g.add_argument("--punch-every", type=float, default=SUP)
    g.add_argument("--punch-hold", type=float, default=SUP)
    g.add_argument("--punch-zoom", type=float, default=SUP)

def add_whisper_args(p):
    g = p.add_argument_group("whisper")
    g.add_argument("--model", choices=["tiny", "base", "small"], default="base")
    g.add_argument("--src-lang", default="auto",
                   help="auto | en | zh | ko | ja | hi | th | vi | id | es | fr | de | ru | ...")
    g.add_argument("--no-batch", action="store_true")
    g.add_argument("--max-min", type=int, default=0)

def settings_for(proj, args):
    s = proj.settings
    for k, v in vars(args).items():
        if hasattr(s, k):
            setattr(s, k, v)
    if s.rate is not None:
        s.rate = max(-50, min(100, int(s.rate)))
    s.max_speed = max(1.0, min(2.0, s.max_speed))
    s.zoom = max(1.0, min(1.25, s.zoom))
    s.sub_size = max(3.0, min(12.0, s.sub_size))
    s.sub_pos = max(0, min(100, s.sub_pos))
    s.voice_db = max(-10.0, min(15.0, float(s.voice_db)))
    s.loud_lufs = max(-24.0, min(-8.0, float(s.loud_lufs)))
    s.render_workers = max(0, min(16, int(s.render_workers)))
    if s.mirror_every is None:
        s.mirror_every = 5.0
    s.mirror_every = float(s.mirror_every)
    s.punch_every = max(1.0, float(s.punch_every))
    s.punch_hold = max(0.1, min(float(s.punch_hold), s.punch_every - 0.5))
    s.punch_zoom = max(1.02, min(1.4, float(s.punch_zoom)))
    s.bgm_vol = max(0.0, min(1.0, float(s.bgm_vol)))
    s.bg_vol = max(0.0, min(2.0, float(s.bg_vol)))
    s.split_min = max(0.0, float(s.split_min))
    if s.voice:
        valid = [v for v, _ in LANG_CONF[s.lang]["edge_voices"]]
        if s.voice not in valid:
            log(f"⚠️ voice '{s.voice}' က {s.lang} စာရင်းထဲမှာ မပါဘူး — default သုံးမယ်")
            s.voice = ""
    return s

def _cookies(args):
    return getattr(args, "cookies", None) or os.environ.get("YT_COOKIES") or None

def cmd_init(args):
    prog = Progress()
    proj = init_project(args.dir, args.source, args.height, _cookies(args), prog)
    prog.done()
    print(f"✅ Project: {proj.path}\n   video: {proj.video}")
    return proj

def cmd_transcribe(args, proj=None):
    proj = proj or Project.load(args.dir)
    lang = getattr(args, "lang", None) or proj.settings.lang
    prog = Progress()
    info = run_transcribe(proj, args.model, args.src_lang, not args.no_batch, args.max_min,
                          lang, prog)
    prog.done()
    nparts = len(build_prompt_chunks(proj.units, lang))
    print(f"✅ {info}\n   Prompt: {proj.prompt_file}  (+ prompt_part01..{nparts:02d}.txt)")
    return proj

def cmd_prompt(args):
    proj = Project.load(args.dir)
    lang = getattr(args, "lang", None) or proj.settings.lang
    path = write_prompt(proj, lang)
    s = proj.settings
    s.lang = lang
    proj.update_settings(s)
    proj.save()
    if args.print:
        print(open(path, encoding="utf-8").read())
    else:
        print(f"✅ {path}")

def cmd_apply(args, proj=None, file=None):
    proj = proj or Project.load(args.dir)
    file = file or getattr(args, "file", None) or proj.translated_file
    if file == "-":
        text = sys.stdin.read()
    else:
        if not os.path.exists(file):
            sys.exit(f"❌ ဖိုင် မတွေ့ပါ: {file}")
        with open(file, encoding="utf-8") as f:
            text = f.read()
    lang = getattr(args, "lang", None) or proj.settings.lang
    got, missing = apply_translation(proj, text, lang)
    print(f"✅ ဖြည့်ပြီး {got}/{len(proj.units)} ကြောင်း"
          + (f" · မပါသေးတာ: {missing[:15]}" if missing else ""))
    return not missing

def cmd_render(args, proj=None):
    proj = proj or Project.load(args.dir)
    s = settings_for(proj, args)
    prog = Progress()
    res = run_render(proj, s, os.environ.get("EDGE_TTS_PROXY") or None, prog)
    prog.done()
    out = args.output
    if out:
        shutil.copy(res["final"], out)
    else:
        out = res["final"]
    mb = os.path.getsize(out) / 1e6
    print(f"\n✅ ပြီးပြီ: {out}  ({mb:.1f} MB)")
    print(f"   {res['new_dur']:.1f}s (မူရင်း {res['old_dur']:.1f}s)")
    if s.split and s.split_min and s.split_min > 0:
        prefix = os.path.splitext(out)[0]
        for old in glob.glob(prefix + "_part*.mp4"):
            try:
                os.remove(old)
            except OSError:
                pass
        parts = split_video(out, prefix, s.split_min)
        if len(parts) > 1:
            print(f"✂️ {len(parts)} ပိုင်း ခွဲပြီး:")
            for p_ in parts:
                print(f"   {p_}  ({fmt_t(probe_duration(p_))})")
    t = {**{"transcribe": proj.data["timings"].get("transcribe", 0)}, **res["timings"]}
    print("⏱️\n" + timing_table({k: v for k, v in t.items() if v}))

def cmd_preview(args):
    proj = Project.load(args.dir)
    s = settings_for(proj, args)
    font = find_font(s.lang, s.font)
    out = args.output or os.path.join(proj.path, "preview.png")
    make_preview_frame(proj.video, out, s, LANG_CONF[s.lang]["sample"], font,
                       LANG_CONF[s.lang]["is_mm"], getattr(args, "at", 0.0) or 0.0)
    print(f"✅ {out}")

def cmd_run(args):
    args.dir = args.dir or os.path.join("work", "recap")
    proj = cmd_init(args)
    s = settings_for(proj, args)
    proj.update_settings(s)
    proj.save()
    args.lang = s.lang
    if not proj.units:
        cmd_transcribe(args, proj)
    else:
        log("• units ရှိပြီးသား၊ whisper ကျော်မယ်")
        write_prompt(proj, s.lang)
    src = args.translated or proj.translated_file
    if not os.path.exists(src):
        print(f"\n📋 Prompt: {proj.prompt_file}")
        if not sys.stdin.isatty():
            sys.exit(f"\n⏸️ translated ဖိုင်မရှိလို့ ရပ်လိုက်တယ်")
        input("   ③ ပြီးရင် Enter နှိပ်ပါ ▶ ")
    if not cmd_apply(args, proj, src):
        sys.exit("❌ စာကြောင်း မပြည့်သေးပါ")
    cmd_render(args, proj)

def cmd_ui(args):
    launch_ui()

def build_parser():
    p = argparse.ArgumentParser(prog="recap.py",
                                description="Recap video dubber")
    p.add_argument("--version", action="version", version=f"recap-cli {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init"); a.add_argument("source")
    a.add_argument("-d", "--dir", required=True)
    a.add_argument("--height", type=int, default=0); a.add_argument("--cookies")
    a.set_defaults(fn=cmd_init)
    a = sub.add_parser("transcribe"); a.add_argument("dir")
    a.add_argument("--lang", type=resolve_lang, default=None); add_whisper_args(a)
    a.set_defaults(fn=cmd_transcribe)
    a = sub.add_parser("prompt"); a.add_argument("dir")
    a.add_argument("--lang", type=resolve_lang, default=None)
    a.add_argument("--print", action="store_true"); a.set_defaults(fn=cmd_prompt)
    a = sub.add_parser("apply"); a.add_argument("dir")
    a.add_argument("file", nargs="?"); a.add_argument("--lang", type=resolve_lang, default=None)
    a.set_defaults(fn=cmd_apply)
    a = sub.add_parser("render"); a.add_argument("dir"); a.add_argument("-o", "--output")
    add_style_args(a); a.set_defaults(fn=cmd_render)
    a = sub.add_parser("preview"); a.add_argument("dir"); a.add_argument("-o", "--output")
    a.add_argument("--at", type=float, default=0.0); add_style_args(a); a.set_defaults(fn=cmd_preview)
    a = sub.add_parser("run"); a.add_argument("source")
    a.add_argument("-d", "--dir"); a.add_argument("--translated")
    a.add_argument("-o", "--output"); a.add_argument("--cookies")
    add_whisper_args(a); add_style_args(a); a.set_defaults(fn=cmd_run)
    a = sub.add_parser("ui"); a.set_defaults(fn=cmd_ui)
    return p

# ======================================================================
# Web UI (Gradio) — DARK MODE ONLY
# ======================================================================
def launch_ui():
    import gradio as gr

    BASE = os.path.join(os.getcwd(), "work_ui")
    os.makedirs(BASE, exist_ok=True)
    PORT = int(os.environ.get("PORT", "7860"))
    LANGS = {"မြန်မာ": "my", "အင်္ဂလိပ်": "en"}

    HIDDEN_EDGE_VOICES = {"my-MM-NilarNeural"}

    def voices_for(code):
        voices = [v for v, _ in LANG_CONF[code]["edge_voices"]
                  if v not in HIDDEN_EDGE_VOICES]
        if code == "my" and "my-MM-ThihaNeural" in voices:
            voices.remove("my-MM-ThihaNeural")
            voices.insert(0, "my-MM-ThihaNeural")
        return voices

    def _cb(progress):
        return lambda frac, label=None: progress(frac, desc=label or "")

    def _path(f):
        if not f:
            return ""
        return f if isinstance(f, str) else getattr(f, "name", "")

    # Persist the ONNX clone reference in work_ui and also find a reference audio
    # committed directly to the Hugging Face Space repository on a fresh launch.
    CLONE_REF_DIR = os.path.join(BASE, "saved_voice")
    os.makedirs(CLONE_REF_DIR, exist_ok=True)
    _AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".aac"}

    def _existing_clone_reference():
        # Keep a previously uploaded UI reference as the first choice.
        try:
            for name in sorted(os.listdir(CLONE_REF_DIR)):
                path = os.path.join(CLONE_REF_DIR, name)
                if name.startswith("reference.") and os.path.isfile(path):
                    return path
        except OSError:
            pass

        # Optional explicit path; relative paths are resolved from the Space repo.
        configured = os.environ.get("VOICE_CLONE_REFERENCE", "").strip()
        if configured:
            configured = os.path.expanduser(configured)
            if not os.path.isabs(configured):
                configured = os.path.join(os.getcwd(), configured)
            if os.path.isfile(configured) and os.path.splitext(configured)[1].lower() in _AUDIO_EXTS:
                log(f"Voice Clone reference loaded from configured Space file: {configured}")
                return configured

        # Convenient repo-root naming: reference.wav, voice_reference.mp3,
        # or vox_clone_reference.m4a. Also check an assets/ folder.
        roots = [os.getcwd(), os.path.join(os.getcwd(), "assets")]
        preferred = {"reference", "voice_reference", "vox_clone_reference"}
        for root in roots:
            try:
                for name in sorted(os.listdir(root)):
                    path = os.path.join(root, name)
                    stem, ext = os.path.splitext(name)
                    if (os.path.isfile(path) and ext.lower() in _AUDIO_EXTS
                            and stem.lower() in preferred):
                        log(f"Voice Clone reference loaded from Space files: {path}")
                        return path
            except OSError:
                continue

        # If the repo has exactly one supported audio file at its root, use it
        # automatically. With multiple files, don't guess the user's voice.
        try:
            candidates = [os.path.join(os.getcwd(), name) for name in os.listdir(os.getcwd())
                          if os.path.isfile(os.path.join(os.getcwd(), name))
                          and os.path.splitext(name)[1].lower() in _AUDIO_EXTS]
            if len(candidates) == 1:
                log(f"Voice Clone reference auto-selected from the only Space audio file: {candidates[0]}")
                return candidates[0]
            if len(candidates) > 1:
                log("Multiple audio files found in the Space root. Set VOICE_CLONE_REFERENCE="
                    "<filename> or name the desired file reference.wav.")
        except OSError:
            pass
        return None

    SAVED_CLONE_REFERENCE = _existing_clone_reference()

    def save_clone_reference(upload):
        nonlocal SAVED_CLONE_REFERENCE
        source = _path(upload)
        if not source or not os.path.isfile(source):
            return SAVED_CLONE_REFERENCE
        ext = os.path.splitext(source)[1].lower()
        if ext not in _AUDIO_EXTS:
            raise gr.Error("Reference audio ဖိုင်အမျိုးအစား မထောက်ပံ့ပါ")
        destination = os.path.join(CLONE_REF_DIR, "reference" + ext)
        if os.path.abspath(source) != os.path.abspath(destination):
            for name in os.listdir(CLONE_REF_DIR):
                old_path = os.path.join(CLONE_REF_DIR, name)
                if name.startswith("reference.") and os.path.isfile(old_path) and old_path != destination:
                    os.remove(old_path)
            shutil.copy2(source, destination)
        SAVED_CLONE_REFERENCE = destination
        return destination

    def _cookies_path(text):
        text = (text or "").strip()
        if not text:
            return None
        # Accept both the normal Netscape export and the JSON format produced
        # by several mobile/browser cookie extensions.  Some exporters omit
        # the Netscape header, so restore it when the rows are valid.
        raw = text.lstrip("\ufeff")
        if raw.startswith("[") or raw.startswith("{"):
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    data = data.get("cookies", data.get("items", []))
                rows = []
                for c in data if isinstance(data, list) else []:
                    if not isinstance(c, dict) or not c.get("name"):
                        continue
                    domain = str(c.get("domain") or ".youtube.com")
                    include = "TRUE" if domain.startswith(".") else "FALSE"
                    path = str(c.get("path") or "/")
                    secure = "TRUE" if c.get("secure") else "FALSE"
                    exp = c.get("expirationDate", c.get("expires", 0))
                    try:
                        exp = int(float(exp)) if float(exp) > 0 else 0
                    except Exception:
                        exp = 0
                    rows.append("\t".join((domain, include, path, secure, str(exp),
                                           str(c.get("name", "")), str(c.get("value", "")))))
                if not rows:
                    raise ValueError("JSON ထဲမှာ cookie row မတွေ့ပါ")
                raw = "# Netscape HTTP Cookie File\n" + "\n".join(rows)
            except Exception as ex:
                raise ValueError("Cookies JSON format မမှန်ပါ: " + str(ex)[:180])
        else:
            lines = raw.splitlines()
            valid_rows = [ln for ln in lines
                          if ln.strip() and not ln.lstrip().startswith("#")
                          and len(ln.split("\t")) >= 7]
            if valid_rows and not raw.lower().startswith("# netscape"):
                raw = "# Netscape HTTP Cookie File\n" + raw
            elif not valid_rows:
                # Also accept the one-line Cookie request-header form copied
                # from browser DevTools: name=value; name2=value2.  A header
                # has no domain metadata, so place it on both domains used by
                # YouTube authentication.
                pairs = []
                for item in raw.replace("\r", " ").replace("\n", " ").split(";"):
                    item = item.strip()
                    if "=" not in item:
                        continue
                    name, value = item.split("=", 1)
                    name, value = name.strip(), value.strip()
                    if name and value:
                        pairs.append((name, value))
                if not pairs:
                    raise ValueError(
                        "Cookies format မမှန်ပါ။ Netscape cookies.txt၊ browser JSON export သို့မဟုတ် name=value; name2=value2 ပုံစံကို paste လုပ်ပါ")
                rows = []
                for domain in (".youtube.com", ".google.com"):
                    for name, value in pairs:
                        rows.append("\t".join((domain, "TRUE", "/", "TRUE", "0",
                                               name, value)))
                raw = "# Netscape HTTP Cookie File\n" + "\n".join(rows)
        path = os.path.join(BASE, "yt_cookies.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(raw.rstrip("\n") + "\n")
        return path

    def _source(url):
        return extract_url(url or "")

    def _quality_height(value):
        return {"720p": 720, "1080p": 1080, "မူရင်း HD": 0}.get(str(value), 720)

    def _pbar(frac, width=20):
        frac = max(0.0, min(float(frac), 1.0))
        fill = int(width * frac)
        return "█" * fill + "░" * (width - fill)

    def _ensure_video(url, height, cb, cookies=None):
        source = _source(url)
        if not source:
            raise gr.Error("Video link ထည့်ပါ၊ ဒါမှမဟုတ် Video ဖိုင် Upload လုပ်ပါ")
        # height=0 means Original HD: no yt-dlp height cap.
        dl_h = int(height)
        key = source + f"|{dl_h}"
        if os.path.isfile(source):
            key += f"|{os.path.getsize(source)}"
        pdir = os.path.join(BASE, hashlib.md5(key.encode()).hexdigest()[:10])
        dl_prog = Progress(0.0, 1.0, parent=lambda f, l=None: cb(f, "Video ယူနေတယ်..."))
        proj = init_project(pdir, source, dl_h,
                            cookies or os.environ.get("YT_COOKIES"), dl_prog)
        return pdir, proj

    dark_head = """
<script>
(function () {
  const editorId = "recap-video-upload";
  let currentVideo = null, layer = null, resizeObserver = null;
  const ids = {l:"crop-left", r:"crop-right", t:"crop-top", b:"crop-bottom", sub:"subtitle-position", size:"subtitle-size", enabled:"subtitle-enabled", part:"part-label-enabled", px:"part-label-x", py:"part-label-y", ps:"part-label-size", bx:"extra-blur-x", by:"extra-blur-y", bw:"extra-blur-w", bh:"extra-blur-h", be:"extra-blur-enabled"};
  function control(id) { return document.querySelector("#" + id + " input"); }
  function read(id) { const e=control(id); return e ? (Number(e.value)||0) : 0; }
  function write(id,v) {
    const e=control(id); if(!e) return;
    const lo=Number(e.min)||0, hi=Number(e.max)||100;
    e.value=String(Math.max(lo,Math.min(hi,v)));
    e.dispatchEvent(new Event("input",{bubbles:true}));
    e.dispatchEvent(new Event("change",{bubbles:true}));
  }
  function align() {
    if(!currentVideo || !layer || !currentVideo.isConnected) return;
    const r=currentVideo.getBoundingClientRect();
    if(r.width<10 || r.height<10) { layer.style.display="none"; return; }
    layer.style.display="block"; layer.style.left=r.left+"px"; layer.style.top=r.top+"px";
    layer.style.width=r.width+"px"; layer.style.height=r.height+"px";
    draw();
  }
  function boxWidth() { return layer ? layer.getBoundingClientRect().width : 0; }
  function draw() {
    if(!layer) return;
    const l=read(ids.l), r=read(ids.r), t=read(ids.t), b=read(ids.b);
    const crop=layer.querySelector(".recap-crop-frame");
    crop.style.left=l+"%"; crop.style.right=r+"%"; crop.style.top=t+"%"; crop.style.bottom=b+"%";
    layer.querySelector(".top").style.height=t+"%";
    layer.querySelector(".bottom").style.height=b+"%";
    layer.querySelector(".left").style.cssText=`left:0;top:${t}%;bottom:${b}%;width:${l}%`;
    layer.querySelector(".right").style.cssText=`right:0;top:${t}%;bottom:${b}%;width:${r}%`;
    const sample=layer.querySelector(".recap-subtitle-sample");
    sample.style.top=read(ids.sub)+"%";
    sample.style.width="92%"; sample.style.height="12%";
    sample.style.fontSize=`${Math.max(12,Math.min(52,boxWidth()*read(ids.size)/100))}px`;
    const enabled=document.querySelector("#"+ids.enabled+" input[type=checkbox]");
    sample.style.display=enabled && !enabled.checked ? "none" : "block";
    sample.style.background="transparent";
    const part=layer.querySelector(".recap-part-label-sample");
    part.style.left=read(ids.px)+"%"; part.style.top=read(ids.py)+"%";
    part.style.fontSize=`${Math.max(12,Math.min(72,boxWidth()*read(ids.ps)/100))}px`;
    const partOn=document.querySelector("#"+ids.part+" input[type=checkbox]");
    part.style.display=partOn && partOn.checked ? "block" : "none";
    const extra=layer.querySelector(".recap-extra-blur-sample");
    extra.style.left=read(ids.bx)+"%"; extra.style.top=read(ids.by)+"%";
    extra.style.width=read(ids.bw)+"%"; extra.style.height=read(ids.bh)+"%";
    const extraOn=document.querySelector("#"+ids.be+" input[type=checkbox]");
    extra.style.display=extraOn && extraOn.checked ? "flex" : "none";
  }
  function bindVideo() {
    const host=document.getElementById(editorId);
    const video=host && host.querySelector("video");
    if(!video) { if(layer) layer.style.display="none"; return; }
    if(currentVideo!==video) {
      currentVideo=video;
      if(layer) layer.remove();
      layer=document.createElement("div"); layer.className="recap-edit-layer";
      layer.innerHTML='<div class="recap-crop-shade top"></div><div class="recap-crop-shade bottom"></div><div class="recap-crop-shade left"></div><div class="recap-crop-shade right"></div><div class="recap-crop-frame"><button type="button" data-edge="l" aria-label="Crop left"></button><button type="button" data-edge="r" aria-label="Crop right"></button><button type="button" data-edge="t" aria-label="Crop top"></button><button type="button" data-edge="b" aria-label="Crop bottom"></button></div><div class="recap-subtitle-sample" title="Drag subtitle to move">မင်္ဂလာပါ၊ စာတန်းထိုး နမူနာ ဖြစ်ပါတယ်။</div><div class="recap-part-label-sample" title="Drag to move; handle to resize">Part-1<span class="recap-resize-handle part-handle"></span></div><div class="recap-extra-blur-sample" title="Drag to move; handle to resize extra blur">BLUR<span class="recap-resize-handle blur-handle"></span></div>';
      document.body.appendChild(layer);
      let drag=null, dragStart=null;
      layer.addEventListener("pointerdown",e=>{
        const edge=e.target.dataset.edge;
        const q=layer.getBoundingClientRect();
        const px=(e.clientX-q.left)*100/q.width, py=(e.clientY-q.top)*100/q.height;
        if(e.target.closest(".part-handle")) drag="part-resize";
        else if(e.target.closest(".blur-handle")) drag="blur-resize";
        else if(e.target.closest(".recap-extra-blur-sample")) drag="blur-move";
        else if(e.target.closest(".recap-part-label-sample")) drag="part-move";
        else if(e.target.closest(".recap-subtitle-sample")) drag="sub";
        else if(edge) drag=edge; else return;
        dragStart={x:px,y:py,px:read(ids.px),py:read(ids.py),ps:read(ids.ps),bx:read(ids.bx),by:read(ids.by),bw:read(ids.bw),bh:read(ids.bh)};
        e.preventDefault(); e.stopPropagation();
        const capture=e.target.closest(".recap-part-label-sample,.recap-subtitle-sample,.recap-extra-blur-sample") || e.target;
        if(capture.setPointerCapture) capture.setPointerCapture(e.pointerId);
      });
      layer.addEventListener("pointermove",e=>{
        if(!drag || !dragStart) return;
        const q=layer.getBoundingClientRect();
        const x=Math.max(0,Math.min(100,(e.clientX-q.left)*100/q.width));
        const y=Math.max(0,Math.min(100,(e.clientY-q.top)*100/q.height));
        const dx=x-dragStart.x, dy=y-dragStart.y;
        if(drag==="sub") write(ids.sub,Math.round(y));
        else if(drag==="part-move") {write(ids.px,dragStart.px+dx);write(ids.py,dragStart.py+dy);}
        else if(drag==="part-resize") write(ids.ps,dragStart.ps+(dx+dy)*0.18);
        else if(drag==="blur-move") {write(ids.bx,Math.max(0,Math.min(100-dragStart.bw,dragStart.bx+dx)));write(ids.by,Math.max(0,Math.min(100-dragStart.bh,dragStart.by+dy)));}
        else if(drag==="blur-resize") {write(ids.bw,Math.max(3,Math.min(100-dragStart.bx,dragStart.bw+dx)));write(ids.bh,Math.max(3,Math.min(100-dragStart.by,dragStart.bh+dy)));}
        else if(drag==="l") write(ids.l,Math.min(40,x));
        else if(drag==="r") write(ids.r,Math.min(40,100-x));
        else if(drag==="t") write(ids.t,Math.min(40,y));
        else if(drag==="b") write(ids.b,Math.min(40,100-y));
        draw();
      });
      ["pointerup","pointercancel","lostpointercapture"].forEach(n=>layer.addEventListener(n,()=>{drag=null;dragStart=null;}));
      if(resizeObserver) resizeObserver.disconnect();
      resizeObserver=new ResizeObserver(align); resizeObserver.observe(video);
    }
    align();
  }
  document.addEventListener("input",e=>{if(Object.values(ids).some(id=>document.querySelector("#"+id)?.contains(e.target))) draw();},true);
  document.addEventListener("change",e=>{if(Object.values(ids).some(id=>document.querySelector("#"+id)?.contains(e.target))) draw();},true);
  window.addEventListener("resize",align); window.addEventListener("scroll",align,true);
  const mo=new MutationObserver(bindVideo);
  function start(){ if(document.body) mo.observe(document.body,{childList:true,subtree:true}); bindVideo(); }
  if(document.readyState==="loading") document.addEventListener("DOMContentLoaded",start,{once:true}); else start();
  setInterval(bindVideo,700);
})();
</script>
"""
    ui_kw = {
        "title": "Recap → Burmese / English",
        "theme": gr.themes.Base(primary_hue="indigo", secondary_hue="purple", neutral_hue="slate"),
        "css": ":root, html, body, gradio-app { color-scheme: dark; }"
               " body, gradio-app, .gradio-container { background: #0b0f19 !important; }"
               " footer {display:none !important;}"
               " #crop-left, #crop-right, #crop-top, #crop-bottom, #part-label-x, #part-label-y, #part-label-size, #extra-blur-x, #extra-blur-y, #extra-blur-w, #extra-blur-h {display:none !important;}"
               " .recap-edit-layer { position:fixed; z-index:99999; pointer-events:none; overflow:hidden; }"
               " .recap-crop-shade { position:absolute; background:rgba(5,10,20,.38); pointer-events:none; }"
               " .recap-crop-frame { position:absolute; border:2px solid #30d9ff; box-shadow:0 0 0 1px #061018; pointer-events:none; }"
               " .recap-crop-frame button { position:absolute; display:block; width:20px;height:20px;padding:0;border-radius:50%; border:2px solid #061018;background:#30d9ff;pointer-events:auto;touch-action:none; }"
               " .recap-crop-frame button[data-edge=l] { left:-11px;top:50%;cursor:ew-resize; } .recap-crop-frame button[data-edge=r] { right:-11px;top:50%;cursor:ew-resize; }"
               " .recap-crop-frame button[data-edge=t] { top:-11px;left:50%;cursor:ns-resize; } .recap-crop-frame button[data-edge=b] { bottom:-11px;left:50%;cursor:ns-resize; }"
               " .recap-subtitle-sample { position:absolute;left:50%;transform:translate(-50%,-50%);color:#ffd43b;font-weight:800;font-size:clamp(15px,2.4vw,30px);line-height:1.25;text-shadow:0 2px 4px #000,2px 0 #000,-2px 0 #000,0 -2px #000;background:transparent;border-radius:0;padding:5px 12px;white-space:normal;text-align:center;max-width:98%;width:92%;min-height:5%;box-sizing:border-box;pointer-events:auto;touch-action:none;cursor:ns-resize;user-select:none;}"
               " .recap-part-label-sample { position:absolute;transform:translate(-50%,-50%);color:#ffd43b;font-weight:900;text-shadow:0 2px 4px #000,2px 0 #000,-2px 0 #000,0 -2px #000;white-space:nowrap;pointer-events:auto;touch-action:none;cursor:move;user-select:none;padding:8px 12px;}"
               " .recap-extra-blur-sample { position:absolute;box-sizing:border-box;align-items:center;justify-content:center;border:2px dashed #ffd43b;background:rgba(70,80,100,.55);color:#fff;font:bold 12px sans-serif;pointer-events:auto;touch-action:none;cursor:move;user-select:none; }"
               " .recap-resize-handle { position:absolute;right:-8px;bottom:-8px;width:20px;height:20px;border:2px solid #111;border-radius:50%;background:#ffd43b;pointer-events:auto;touch-action:none;cursor:nwse-resize;}",
        "js": "() => { document.documentElement.classList.add('dark'); document.body.classList.add('dark'); }",
        "head": dark_head,
    }
    try:
        bp = set(inspect.signature(gr.Blocks.__init__).parameters)
    except Exception:
        bp = set(ui_kw)
    blocks_kw = {k: v for k, v in ui_kw.items() if k in bp}
    launch_kw = {k: v for k, v in ui_kw.items() if k not in bp}

    FETCH = {}

    def start_fetch(url, upload, quality):
        height = _quality_height(quality)
        source = _source(_path(upload) or url)
        if not source:
            raise gr.Error("Video link ထည့်ပါ၊ ဒါမှမဟုတ် Video ဖိုင် Upload လုပ်ပါ")
        jid = uuid.uuid4().hex[:8]
        st = {"f": 0.0, "label": "Video ယူနေတယ်...", "res": None, "err": None,
              "done": False, "t0": time.time()}
        FETCH[jid] = st

        def cb(f, label=None):
            st["f"] = max(0.0, min(float(f), 1.0))
            if label:
                st["label"] = label

        def work():
            try:
                st["res"] = _ensure_video(source, height, cb)
            except BaseException as ex:
                st["err"] = ex
            finally:
                st["done"] = True

        threading.Thread(target=work, daemon=True).start()
        return jid, "⏳ စတင်နေတယ်...", gr.Timer(active=True)

    def _preview(pdir, lang_name, height, aspect, zoom, crop, flip, sub, sub_size,
                 sub_pos, sweep, cl, cr, ct, cb, pv_t, part_label, box_width, box_height,
                 extra_blur_enabled, extra_blur_x, extra_blur_y, extra_blur_w, extra_blur_h, strict):
        if not pdir or not os.path.exists(os.path.join(pdir, "src.mp4")):
            if strict:
                raise gr.Error("Video link ထည့်ပြီး ⬇️ အရင်နှိပ်ပါ")
            return gr.skip()
        code = LANGS[lang_name]
        try:
            proj = Project.load(pdir)
            s = proj.settings
            s.lang, s.height, s.aspect, s.zoom = code, int(height), str(aspect or "9:16"), float(zoom)
            s.crop, s.flip = bool(crop), bool(flip)
            s.mirror_every = 5.0   # hidden default
            s.sub = bool(sub)
            s.sub_box = False
            s.sub_size, s.sub_pos, s.sub_sweep = float(sub_size), int(sub_pos), bool(sweep)
            s.sub_box_width, s.sub_box_height = float(box_width), float(box_height)
            s.extra_blur_enabled = bool(extra_blur_enabled)
            s.extra_blur_x, s.extra_blur_y = float(extra_blur_x), float(extra_blur_y)
            s.extra_blur_w, s.extra_blur_h = float(extra_blur_w), float(extra_blur_h)
            s.crop_l, s.crop_r, s.crop_t, s.crop_b = float(cl), float(cr), float(ct), float(cb)
            s.render_workers = 4   # hidden default
            font = find_font(code, s.font) if s.sub else None
            for old in glob.glob(os.path.join(pdir, "preview_*.png")):
                try:
                    os.remove(old)
                except OSError:
                    pass
            out = os.path.join(pdir, f"preview_{int(time.time() * 1000)}.png")
            make_preview_frame(proj.video, out, s, LANG_CONF[code]["sample"], font,
                               LANG_CONF[code]["is_mm"], float(pv_t or 0.0),
                               bool(part_label))
            return out
        except Exception as ex:
            log(f"preview error: {ex}")
            if strict:
                raise gr.Error(str(ex)[:400])
            return gr.skip()

    def preview_auto(*a):
        return _preview(*a, False)

    def preview_tap_to_seek(image_path, evt):
        """Convert a tap position on the preview image into a 0..PREVIEW_SECS time."""
        if not image_path:
            return gr.skip()
        try:
            xy = getattr(evt, "index", None)
            if not isinstance(xy, (tuple, list)) or len(xy) < 1:
                return gr.skip()
            x = float(xy[0])
            with Image.open(image_path) as im:
                width = max(1, int(im.width))
            t = max(0.0, min(PREVIEW_SECS, (x / width) * PREVIEW_SECS))
            return gr.update(value=round(t, 1))
        except Exception:
            return gr.skip()

    def poll_fetch(jid, *pv):
        st = FETCH.get(jid) if jid else None
        if st is None:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.Timer(active=False), gr.skip()
        elapsed = time.time() - st["t0"]
        if not st["done"]:
            if st["f"] >= 1.0:
                msg = "🔄 MP4 ပြင်ဆင်နေတယ်"
            else:
                msg = f"⬇️ {st['label']} {int(st['f'] * 100)}%"
            return gr.skip(), f"{msg} · {elapsed:.0f}s", gr.skip(), gr.skip(), gr.skip(), gr.skip()
        FETCH.pop(jid, None)
        if st["err"] is not None:
            return "", f"❌ {str(st['err'])[:500]}", gr.skip(), gr.skip(), gr.Timer(active=False), gr.skip()
        pdir, proj = st["res"]
        mb = os.path.getsize(proj.video) / 1e6
        dur = probe_duration(proj.video)
        pv = list(pv)
        pv[14] = 0.0
        img = _preview(pdir, *pv, False)
        return (pdir, f"✅ Video ရပြီ ({mb:.1f} MB · {fmt_t(dur)}) · Video ပေါ်မှာ စာတန်းနဲ့ Crop ကိုတိုက်ရိုက်ချိန်ပါ",
                img, 0.0, gr.Timer(active=False), proj.video)

    TRANS = {}

    def start_step1(url, upload, mode, lang_name, model, src_lang, max_min, quality):
        height = _quality_height(quality)
        source = _source(_path(upload) or url)
        if not source:
            raise gr.Error("Video link ထည့်ပါ၊ ဒါမှမဟုတ် Video ဖိုင် Upload လုပ်ပါ")
        subtitle_mode = mode in ("မြန်မာစာတန်းသီးသန့်", "Dub", "မြန်မာစာတန်းထိုး + အသံ")
        code = "my" if subtitle_mode else LANGS[lang_name]
        jid = uuid.uuid4().hex[:8]
        st = {"f": 0.0, "label": "စတင်နေတယ်...", "res": None, "err": None,
              "done": False, "t0": time.time()}
        TRANS[jid] = st

        def cb(f, label=None):
            st["f"] = max(0.0, min(float(f), 1.0))
            if label:
                st["label"] = label

        def work():
            try:
                cb(0.0, "Video ယူနေတယ်...")
                pdir, proj = _ensure_video(source, height,
                                           lambda f, l=None: cb(f * 0.2, l))
                tr = Progress(0.2, 1.0, parent=lambda f, l=None: cb(f, l))
                info = run_transcribe(proj, model, src_lang, True, int(max_min), code, tr)
                title = os.path.splitext(os.path.basename(source))[0][:120] or "video"
                if mode == "Dub":
                    chunks = build_dub_prompt_chunks(proj.units, title, proj.data["vdur"])
                elif subtitle_mode:
                    chunks = build_subtitle_prompt_chunks(proj.units)
                else:
                    chunks = build_prompt_chunks(proj.units, code)
                st["res"] = (pdir, info, chunks)
            except BaseException as ex:
                st["err"] = ex
            finally:
                st["done"] = True

        threading.Thread(target=work, daemon=True).start()
        # Start the next video with a clean UI/state so the previous video's
        # prompt parts and rendered files cannot remain visible underneath it.
        return (jid, "⏳ စတင်နေတယ်... 0%", gr.Timer(active=True), gr.update(interactive=False),
                "", [], {}, "", None, None, "")

    def poll_step1(jid):
        st = TRANS.get(jid) if jid else None
        if st is None:
            return (gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                    gr.Timer(active=False), gr.update(interactive=True))
        elapsed = time.time() - st["t0"]
        if not st["done"]:
            pct = int(st["f"] * 100)
            msg = f"⏳ {st['label']}\n\n`[{_pbar(st['f'])}] {pct}%` · {elapsed:.0f}s"
            return gr.skip(), msg, gr.skip(), gr.skip(), gr.skip(), gr.skip()
        TRANS.pop(jid, None)
        if st["err"] is not None:
            return (gr.skip(), f"❌ {str(st['err'])[:500]}", gr.skip(), gr.skip(),
                    gr.Timer(active=False), gr.update(interactive=True))
        pdir, info, chunks = st["res"]
        return (pdir, f"✅ 100% · {info} · Prompt {len(chunks)} ပိုင်း · {elapsed:.0f}s",
                chunks, {}, gr.Timer(active=False), gr.update(interactive=True))

    def step2(pdir, translated, parts, mode, lang_name, voice, tts_engine,
              vox_ref_audio, vox_ref_text, vox_retries, rate, workers,
              bg_original, bg_vol, bgm_file, bgm_vol, voice_db, duck,
              height, aspect, fps, preset, max_speed, crop, flip, zoom,
              sub, blur_box, sub_size, sub_pos, sweep, punch, part_labels,
              part_label_x, part_label_y, part_label_size,
              sub_box_width, sub_box_height, extra_blur_enabled, extra_blur_x, extra_blur_y,
              extra_blur_w, extra_blur_h, crop_l, crop_r, crop_t, crop_b,
              progress=gr.Progress()):
        if not pdir or not os.path.isdir(pdir):
            raise gr.Error("အဆင့် 1 ကို အရင်လုပ်ပါ")
        subtitle_mode = mode in ("မြန်မာစာတန်းသီးသန့်", "Dub", "မြန်မာစာတန်းထိုး + အသံ")
        code = "my" if subtitle_mode else LANGS[lang_name]
        try:
            proj = Project.load(pdir)
            if not proj.units:
                raise RuntimeError("1️⃣ စာသားထုတ် ကို အရင်လုပ်ပါ")
            text = "\n".join((parts or {})[k] for k in sorted(parts or {})) + "\n" + (translated or "")
            got, missing = apply_translation(proj, text, code)
            if missing:
                raise RuntimeError(f"ဘာသာပြန် မပြည့်သေးဘူး ({got}/{len(proj.units)}) · မပါတာ: {missing[:15]}")
            s = proj.settings
            s.lang = code
            s.voice = voice if voice in voices_for(code) else ""
            s.tts_engine = str(tts_engine or "Edge TTS")
            s.vox_ref_audio = save_clone_reference(vox_ref_audio) or SAVED_CLONE_REFERENCE or ""
            s.vox_ref_text = str(vox_ref_text or "")
            s.clone_tau = float(vox_retries if vox_retries is not None else 0.7)
            s.rate, s.tts_workers = int(rate), int(workers)
            s.bgm, s.bgm_vol = _path(bgm_file), max(0.0, min(1.0, float(bgm_vol)))
            s.bg_original = bool(bg_original)
            s.bg_vol = max(0.0, min(2.0, float(bg_vol)))
            s.voice_db, s.duck = float(voice_db), bool(duck)
            s.height, s.aspect, s.fps, s.preset = int(height), str(aspect or "9:16"), int(fps), preset
            s.max_speed, s.crop, s.flip, s.zoom = float(max_speed), bool(crop), bool(flip), float(zoom)
            s.crop_l, s.crop_r, s.crop_t, s.crop_b = (float(crop_l), float(crop_r),
                                                       float(crop_t), float(crop_b))
            s.crf = 27
            # HIDDEN defaults
            s.mirror_every = 5.0        # 5s mirror
            s.render_workers = 0        # auto
            s.split = (str(aspect or "9:16") == "9:16")
            s.split_min = 3.0            # 3 minutes per part
            part_labels = bool(part_labels) and s.split

            s.sub, s.sub_size, s.sub_pos = bool(sub), float(sub_size), int(sub_pos)
            s.sub_box = bool(blur_box)
            s.sub_sweep = bool(sweep)
            s.part_label = bool(part_labels)
            s.part_label_x = max(0.0, min(100.0, float(part_label_x)))
            s.part_label_y = max(0.0, min(100.0, float(part_label_y)))
            s.part_label_size = max(2.0, min(20.0, float(part_label_size)))
            s.sub_box_width = max(20.0, min(100.0, float(sub_box_width)))
            s.sub_box_height = max(35.0, min(250.0, float(sub_box_height)))
            s.extra_blur_enabled = bool(extra_blur_enabled)
            s.extra_blur_x = max(0.0, min(100.0, float(extra_blur_x)))
            s.extra_blur_y = max(0.0, min(100.0, float(extra_blur_y)))
            s.extra_blur_w = max(3.0, min(100.0, float(extra_blur_w)))
            s.extra_blur_h = max(3.0, min(100.0, float(extra_blur_h)))
            s.punch = False
            s.punch_every, s.punch_hold, s.punch_zoom = 3.0, 0.5, 1.15
            # Neon border disabled
            s.neon = False
            s.neon_th = 3
            s.neon_speed = 0.15

            # FIX: အရင် run ရဲ့ final_*.mp4 (နဲ့ _partNN) ဖိုင်တွေကို render မလုပ်ခင် ရှင်းမယ်။
            # အရင်ကတော့ render ပြီးမှ ရှင်းလို့ အခုခွဲထားတဲ့ part ဖိုင်တွေပါ ပျက်သွားတာ။
            for old in glob.glob(os.path.join(pdir, "final_*.mp4")):
                try:
                    os.remove(old)
                except OSError:
                    pass

            prog = Progress(0.0, 1.0, parent=_cb(progress))
            if mode == "မြန်မာစာတန်းသီးသန့်":
                # Preserve original resolution/audio; only burn the translated subtitles.
                s.sub = True
                s.crop = False
                s.flip = False
                s.zoom = 1.0
                # Keep the original video; by default replace its vocal-heavy audio
                # with Demucs-separated background. If unchecked, preserve source audio.
                bg_audio = separate_background(proj) if s.bg_original else None
                res = render_subtitles_original(
                    proj, s, [u["my"] for u in proj.units], prog, audio_path=bg_audio)
                files = [res["final"]]
                out = res["final"]
                split_note = ""
            elif mode in ("Dub", "မြန်မာစာတန်းထိုး + အသံ"):
                # Preserve original visuals, burn the same Burmese subtitles,
                # and use timed Burmese TTS as the output audio track.
                s.lang = "my"
                s.sub = True
                s.crop = False
                s.flip = False
                s.zoom = 1.0
                res = render_subtitles_voice_original(
                    proj, s, [u["my"] for u in proj.units],
                    os.environ.get("EDGE_TTS_PROXY") or None, prog)
                files = [res["final"]]
                out = res["final"]
                split_note = ""
            else:
                res = run_render(proj, s, os.environ.get("EDGE_TTS_PROXY") or None, prog)

                # auto split
                out = os.path.join(pdir, f"final_{code}_{int(time.time())}.mp4")
                shutil.copy(res["final"], out)
                files = [out]
                split_note = ""
                if s.split and s.split_min > 0:
                    # Split first, then label each part independently so Part-1 can never spill into Part-2.
                    parts_out = split_video(out, os.path.splitext(out)[0], s.split_min)
                    if len(parts_out) > 1:
                        labeled_parts = []
                        for part_no, part_path in enumerate(parts_out, 1):
                            if part_labels:
                                label_tmp = part_path + ".label.mp4"
                                add_part_label(part_path, label_tmp, part_no,
                                               s.part_label_x, s.part_label_y, s.part_label_size)
                                os.replace(label_tmp, part_path)
                            labeled_parts.append(part_path)
                        parts_out = labeled_parts
                        files = parts_out
                        durs = [probe_duration(p) for p in parts_out]
                        split_note = (f"\n\n✂️ {len(parts_out)} ပိုင်း: "
                                      + " · ".join(f"P{k + 1} {fmt_t(d)}" for k, d in enumerate(durs)))
                    else:
                        split_note = (f"\n\n✂️ {s.split_min:g} မိနစ်ထက် မရှည်လို့ မခွဲပါ "
                                      f"(ခွဲမယ့် အပိုင်းက {s.split_min:g} မိနစ်စီ)")

        except gr.Error:
            raise
        except Exception as ex:
            raise gr.Error(str(ex)[:600])

        # Keep the main result full length; show Part-N labels across its timeline.
        display_out = out
        if len(files) > 1 and part_labels:
            full_label_tmp = out + ".full_label.mp4"
            add_full_part_labels(out, full_label_tmp, s.split_min,
                                 s.part_label_x, s.part_label_y, s.part_label_size)
            display_out = full_label_tmp
        mb = os.path.getsize(display_out) / 1e6
        return (display_out, files,
                f"✅ ပြီးပြီ · {res['new_dur']:.1f}s (မူရင်း {res['old_dur']:.1f}s) · {mb:.1f} MB"
                + split_note, display_out)

    def reset_all(pdir):
        if pdir and os.path.isdir(pdir) and os.path.abspath(pdir).startswith(BASE):
            shutil.rmtree(pdir, ignore_errors=True)
        # Clear the actual URL textbox as well as every state/output/timer.
        # Previously url was not an output of this handler, so the old link
        # stayed visible even though the project state had been deleted.
        return ("", "", "", "", [], {}, "", None, None, None, "🗑️ ရှင်းပြီး",
                "", "", gr.Timer(active=False), gr.Timer(active=False),
                gr.update(interactive=True), None)

    def make_setter(lo, hi):
        def f(text, parts):
            parts = dict(parts or {})
            text = text or ""
            parts[lo] = text
            if not text.strip():
                return parts, "⏳ မဖြည့်သေး"
            got, missing = check_part(text, lo, hi)
            if missing:
                return parts, f"⚠️ {len(got)}/{hi - lo} · မပါတာ: {missing[:10]}"
            return parts, f"✅ {hi - lo}/{hi - lo}"
        return f

    def on_lang_change(l):
        code = LANGS[l]
        v = voices_for(code)
        return gr.update(choices=v, value=v[0]), gr.update(value=LANG_CONF[code]["rate"])

    def on_tts_engine_change(engine):
        is_vox = str(engine or "").startswith("Voice Clone")
        return gr.update(visible=not is_vox), gr.update(visible=is_vox)

    def revenge_run(media, script, lang_name, voice, tts_engine, vox_ref_audio,
                    vox_ref_text, vox_retries, rate, aspect, height, rev_sub,
                    rev_blur_box, rev_sub_size, rev_sub_pos, rev_sweep,
                    bgm_file, bgm_vol,
                    progress=gr.Progress()):
        mp = _path(media)
        if not mp or not os.path.isfile(mp):
            raise gr.Error("Upload an image or video file")
        if not (script or "").strip():
            raise gr.Error("Enter a TTS script")
        try:
            s = Settings(lang="en")
            s.voice = voice if voice in voices_for("en") else ""
            s.tts_engine = str(tts_engine or "Edge TTS")
            s.vox_ref_audio = _path(vox_ref_audio)
            s.vox_ref_text = str(vox_ref_text or "")
            s.clone_tau = float(vox_retries if vox_retries is not None else 0.7)
            s.rate = int(rate)
            s.render_workers = 0   # auto
            s.bgm = _path(bgm_file) or ""
            s.bgm_vol = max(0.0, min(1.0, float(bgm_vol)))
            s.duck = True
            s.height = int(height)
            s.aspect = aspect if aspect in ("9:16", "16:9") else "9:16"
            s.sub, s.sub_box = bool(rev_sub), bool(rev_blur_box)
            s.sub_size = float(rev_sub_size)
            s.sub_pos, s.sub_sweep = int(rev_sub_pos), bool(rev_sweep)
            pdir = os.path.join(BASE, "rev_" + uuid.uuid4().hex[:8])
            res = run_revenge(pdir, mp, script, s,
                              os.environ.get("EDGE_TTS_PROXY") or None,
                              Progress(0.0, 1.0, parent=_cb(progress)))
        except gr.Error:
            raise
        except Exception as ex:
            raise gr.Error(str(ex)[:600])
        out = res["final"]
        mb = os.path.getsize(out) / 1e6
        return out, out, f"Done · {res['dur']:.1f}s · {res['lines']} lines · {mb:.1f} MB"

    def revenge_preview(media, script, aspect, height, rev_sub, rev_blur_box,
                        rev_sub_size, rev_sub_pos, rev_sweep, preview_time):
        mp = _path(media)
        if not mp or not os.path.isfile(mp):
            return None
        try:
            ext = os.path.splitext(mp)[1].lower()
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                with Image.open(mp) as im:
                    base = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
            else:
                base = _preview_frame_at(mp, BASE, int(height or 720), False,
                                         float(preview_time or 0.0))
            s = Settings(lang="en")
            s.height = int(height or 720)
            s.aspect = aspect if aspect in ("9:16", "16:9") else "9:16"
            s.crop, s.flip, s.mirror_every, s.zoom = False, False, -1.0, 1.0
            s.sub, s.sub_box = bool(rev_sub), bool(rev_blur_box)
            s.sub_size, s.sub_pos, s.sub_sweep = float(rev_sub_size), int(rev_sub_pos), bool(rev_sweep)
            src_h, src_w = base.shape[:2]
            rect = user_crop((0, 0, src_w, src_h), s)
            W, H = out_size(rect, s.height, s.aspect)
            blur_bg = abs((rect[2] / max(1, rect[3])) / ASPECTS[s.aspect] - 1.0) > 0.02
            frame = apply_view(base, rect, W, H, False, blur_bg=blur_bg)
            if s.sub:
                font = find_font("en", s.font)
                if font:
                    txt = clean_text(script or "", "en")
                    sample = (split_for_sub(txt, lang="en")[0] if txt
                              else "She thinks everything is finally over. Then the door opens.")
                    ov = build_overlay(sample, W, H, font,
                                       max(16, int(_sub_base(W, H) * s.sub_size / 100)),
                                       s.sub_pos, alpha=int(s.sub_alpha), color=GOLD,
                                       is_mm=False, box=s.sub_box, box_width=s.sub_box_width, box_height=s.sub_box_height)
                    if ov:
                        blend_overlay(frame, ov, (float(preview_time or 0.0) / PREVIEW_SECS)
                                      if s.sub_sweep else None)
            out = os.path.join(BASE, f"revenge_preview_{uuid.uuid4().hex[:10]}.png")
            cv2.imwrite(out, frame)
            return out
        except Exception as ex:
            log(f"Revenge preview error: {ex}")
            gr.Warning(f"Preview error: {str(ex)[:200]}")
            return None

    def on_mode(m, lang_name):
        if m == "Revenge Eng":
            v = voices_for("en")
            return (gr.update(visible=True), gr.update(visible=False), gr.update(visible=False),
                    gr.update(choices=v, value="en-US-EmmaNeural"), gr.update(value=0))
        if m == "Dub":
            v = voices_for("my")
            return (gr.update(visible=False), gr.update(visible=True), gr.update(visible=False),
                    gr.update(choices=v, value=v[0]), gr.update(value=20))
        code = LANGS[lang_name]
        v = voices_for(code)
        return (gr.update(visible=False), gr.update(visible=True), gr.update(visible=True),
                gr.update(choices=v, value=v[0]), gr.update(value=LANG_CONF[code]["rate"]))

    def render_started():
        return "⏳ အသံထုတ် + Video ပေါင်းနေတယ်... ခဏစောင့်ပါ"


    with gr.Blocks(**blocks_kw) as demo:
        gr.Markdown(f"# 🎙️ Recap → my / de / en / es  `v{__version__}`\n"
                    f"Whisper → Gemini → TTS (Edge / Nara offline) → Smart Sync → စာတန်း · Mirror=5s · Render=4 · Split=3min")
        pdir_state = gr.State("")
        height = gr.State(720)
        mode = gr.Radio(["Recap"], value="Recap", label="Output Mode")
        aspect = gr.Radio(["9:16", "16:9"], value="9:16",
                          label="Video Ratio (9:16 = TikTok/Reels · 16:9 = YouTube)")
        fps = gr.State(24)
        preset = gr.State("ultrafast")
        crop = gr.State(True)
        model = gr.State("base")
        src_lang = gr.State("auto")
        max_min = gr.State(0)
        translated = gr.State("")

        with gr.Accordion("🔊 ဘာသာစကား + အသံ", open=True):
            lang = gr.Radio(list(LANGS), value="မြန်မာ", label="ဘာသာစကား")
            tts_engine = gr.Radio(["Edge TTS", "Voice Clone (ONNX)"], value="Voice Clone (ONNX)",
                                  label="TTS engine")
            with gr.Group(visible=False) as edge_voice_group:
                voice = gr.Dropdown(voices_for("my"), value="my-MM-ThihaNeural",
                                    label="Edge / Nara voice")
            with gr.Group(visible=True) as vox_group:
                vox_ref_audio = gr.File(
                    value=SAVED_CLONE_REFERENCE,
                    label="Reference audio (saved; replace only if needed)",
                    file_types=["audio"], type="filepath")
                vox_ref_audio.upload(save_clone_reference, inputs=vox_ref_audio,
                                     outputs=vox_ref_audio, show_progress="hidden")
                vox_ref_text = gr.State("")
                vox_retries = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Tau")
            with gr.Row():
                rate = gr.Slider(-50, 100, value=LANG_CONF["my"]["rate"], step=5,
                                 label="အသံမြန်နှုန်း (Edge / Nara / Voice Clone) %")
                workers = gr.Slider(1, 10, value=10, step=1, label="TTS တစ်ပြိုင်နက်")
            max_speed = gr.State(1.25)
            lang.change(on_lang_change, lang, [voice, rate])
            tts_engine.change(on_tts_engine_change, tts_engine,
                              [edge_voice_group, vox_group])

        # Optional source-video background track (Demucs removes source vocals).
        bg_original = gr.Checkbox(True, label="🎼 Demucs: မူရင်းလူသံဖယ်ပြီး background အသံ သုံးမယ် (default ON)")
        bg_vol = gr.Slider(0.0, 2.0, value=1.0, step=0.1,
                           label="Background အသံ ပမာဏ (1.0 = ပုံမှန်)")
        bgm_file = gr.State("")
        bgm_vol = gr.State(0.25)
        voice_db = gr.State(0)
        duck = gr.State(True)

        with gr.Group(visible=False) as rev_group:
            gr.Markdown("### Revenge Eng — Image / Video + English Script")
            rev_media = gr.File(label="Upload image or video",
                                file_types=["image", "video"], type="filepath")
            rev_script = gr.Textbox(label="TTS Script (English)", lines=10,
                                    placeholder="Paste your English script here...")
            gr.Markdown("#### Preview — adjust subtitle placement before rendering")
            rev_preview = gr.Image(label="Revenge preview", type="filepath", interactive=False)
            rev_preview_time = gr.Slider(
                0.0, PREVIEW_SECS, value=0.0, step=0.5,
                label="Preview time (video only)")
            with gr.Accordion("Subtitle settings", open=True):
                with gr.Row():
                    rev_sub = gr.Checkbox(True, label="Subtitles")
                    rev_blur_box = gr.State(False)
                    rev_sweep = gr.Checkbox(True, label="Music sweep")
                rev_sub_size = gr.Slider(3.0, 12.0, value=7.0, step=0.5,
                                         label="Subtitle size (% width)")
                rev_sub_pos = gr.Slider(0, 100, value=90, step=1,
                                        label="Subtitle position (0=top, 100=bottom)")
            rev_bgm_file = gr.File(label="Background audio (optional)",
                                   file_types=["audio"], type="filepath")
            rev_bgm_vol = gr.Slider(0.0, 1.0, value=0.15, step=0.05,
                                    label="Background audio volume")
            b_rev = gr.Button("Generate Revenge Video (voice + subtitles)", variant="primary")
            rev_status = gr.Markdown()
            rev_video = gr.Video(label="Result", autoplay=True)
            rev_dl = gr.File(label="Download MP4")


        with gr.Column(visible=True) as recap_group:
            quality = gr.Radio(["720p", "1080p", "မူရင်း HD"], value="720p",
                               label="Video Quality (မူရင်း HD = resolution မကန့်သတ်)")
            gr.Markdown("### 📥 Video")
            url = gr.Textbox(label="Video link (YouTube / TikTok / Rednote) — paste ပြီး Enter",
                             placeholder="https://...")
            video_upload = gr.Video(label="🎬 Video တင်ပြီး ဒီ player ပေါ်မှာ စာတန်း ချိန်ပါ",
                                    sources=["upload"], format="mp4",
                                    elem_id="recap-video-upload")
            b_fetch = gr.Button("⬇️ Video ဆွဲ / Upload + Preview")
            status_fetch = gr.Markdown()

            # Hidden backend target for compatibility; the editable video player above remains visible.
            pv_img = gr.Image(label="9:16 Preview (blur)", type="filepath",
                              interactive=False, visible=False)
            # Internal time state only; no visible preview-time slider.
            pv_t = gr.State(0.0)

            # Keep the slider inputs and IDs for the video overlay's drag-to-crop controls,
            # but hide their visible UI with CSS above.
            crop_l = gr.Slider(0, 40, value=0, step=0.5, label="ဘယ်ဘက် ဖြတ် %", elem_id="crop-left")
            crop_r = gr.Slider(0, 40, value=0, step=0.5, label="ညာဘက် ဖြတ် %", elem_id="crop-right")
            crop_t = gr.Slider(0, 40, value=0, step=0.5, label="အပေါ် ဖြတ် %", elem_id="crop-top")
            crop_b = gr.Slider(0, 40, value=0, step=0.5, label="အောက် ဖြတ် %", elem_id="crop-bottom")

            # Only subtitles in UI (mirror / render workers hidden)
            with gr.Accordion("🎛️ စာတန်း", open=False):
                with gr.Row():
                    sub = gr.Checkbox(True, label="စာတန်း", elem_id="subtitle-enabled")
                    blur_box = gr.State(False)
                    sweep = gr.Checkbox(True, label="🎵 Music sweep")
                    flip = gr.Checkbox(True, label="Mirror")
                    punch = gr.State(False)
                sub_size = gr.Slider(3.0, 12.0, value=7.0, step=0.5, label="စာအရွယ် (% width)", elem_id="subtitle-size")
                sub_pos = gr.Slider(0, 100, value=90, step=1, label="စာတန်း နေရာ (video ပေါ်ဆွဲချိန်ပါ)", elem_id="subtitle-position")
                sub_box_width = gr.State(92)
                sub_box_height = gr.State(100)
                zoom = gr.Slider(1.0, 1.25, value=1.0, step=0.01, label="Zoom")

            part_labels = gr.Checkbox(True, label="Part စာတန်း ပြရန် (video ပေါ်ဆွဲ/အရွယ်ပြောင်း)", elem_id="part-label-enabled")
            part_label_x = gr.Slider(0, 100, value=50, step=0.5, label="Part label X", elem_id="part-label-x")
            part_label_y = gr.Slider(0, 100, value=16, step=0.5, label="Part label Y", elem_id="part-label-y")
            part_label_size = gr.Slider(2, 20, value=7, step=0.5, label="Part label size", elem_id="part-label-size")
            extra_blur_enabled = gr.Checkbox(False, label="အပို Blur box ဖွင့်ရန် (video ပေါ်ဆွဲ/အရွယ်ပြောင်း)", elem_id="extra-blur-enabled")
            extra_blur_x = gr.Slider(0, 100, value=30, step=0.5, label="Extra blur X", elem_id="extra-blur-x")
            extra_blur_y = gr.Slider(0, 100, value=75, step=0.5, label="Extra blur Y", elem_id="extra-blur-y")
            extra_blur_w = gr.Slider(3, 100, value=40, step=0.5, label="Extra blur width", elem_id="extra-blur-w")
            extra_blur_h = gr.Slider(3, 100, value=8, step=0.5, label="Extra blur height", elem_id="extra-blur-h")
            pv_in = [pdir_state, lang, height, aspect, zoom, crop, flip, sub, sub_size, sub_pos,
                     sweep, crop_l, crop_r, crop_t, crop_b, pv_t, part_labels, sub_box_width, sub_box_height,
                     extra_blur_enabled, extra_blur_x, extra_blur_y, extra_blur_w, extra_blur_h]
            # Subtitle position and crop are manipulated directly on the video player.
            fetch_job = gr.State("")
            fetch_timer = gr.Timer(1.0, active=False)
            for c in (lang, aspect, zoom, flip, sub, sub_size, sub_pos, sweep,
                      crop_l, crop_r, crop_t, crop_b, part_labels, part_label_x,
                      part_label_y, part_label_size,
                      extra_blur_enabled, extra_blur_x, extra_blur_y, extra_blur_w, extra_blur_h):
                c.change(preview_auto, pv_in, pv_img,
                         show_progress="hidden", trigger_mode="always_last")
            quality.change(lambda q: _quality_height(q), quality, height).then(
                preview_auto, pv_in, pv_img, show_progress="hidden")
            for trig in (url.submit, b_fetch.click, video_upload.upload):
                trig(start_fetch, [url, video_upload, quality],
                     [fetch_job, status_fetch, fetch_timer])
            fetch_timer.tick(poll_fetch, [fetch_job] + pv_in[1:],
                             [pdir_state, status_fetch, pv_img, pv_t, fetch_timer, video_upload],
                             show_progress="hidden")

            gr.Markdown("### 1️⃣ စာသားထုတ်")
            b1 = gr.Button("1️⃣ စာသားထုတ် (Whisper)", variant="primary")
            status1 = gr.Markdown()
            trans_job = gr.State("")
            trans_timer = gr.Timer(1.0, active=False)
            chunks_state = gr.State([])
            parts_state = gr.State({})

            with gr.Accordion(f"📋 Prompt အပိုင်းများ ({CHUNK} ကြောင်းစီ)", open=False):

                @gr.render(inputs=chunks_state)
                def show_chunks(chunks):
                    if not chunks:
                        gr.Markdown("_1️⃣ နှိပ်ပြီးရင် Prompt အပိုင်းတွေ ဒီမှာ ပေါ်မယ်_")
                        return
                    for k, c in enumerate(chunks):
                        with gr.Accordion(f"Part {k + 1}/{len(chunks)} · [{c['lo']} – {c['hi'] - 1}]",
                                          open=False):
                            gr.Textbox(value=c["text"], lines=3, max_lines=5, interactive=False,
                                       show_copy_button=True, label="① Prompt")
                            box = gr.Textbox(label=f"② Gemini ရလဒ် Part {k + 1}", lines=3, max_lines=5)
                            st = gr.Markdown("⏳ မဖြည့်သေး")
                            box.change(make_setter(c["lo"], c["hi"]), [box, parts_state], [parts_state, st])

            gr.Markdown("### 2️⃣ Output")
            b2 = gr.Button("2️⃣ အသံထုတ် + Video ပေါင်း", variant="primary")
            status2 = gr.Markdown()
            video = gr.Video(label="ရလဒ်", autoplay=True)
            dl = gr.File(label="⬇️ Download MP4 (အပိုင်းခွဲ ဖိုင်များ)", file_count="multiple")
            if hasattr(gr, "DownloadButton"):
                final_download = gr.DownloadButton("⬇️ Final video တိုက်ရိုက် Download")
            else:
                final_download = gr.File(label="⬇️ Final video တိုက်ရိုက် Download", file_count="single")
            b3 = gr.Button("🗑️ အသစ်ပြန်စ")
            mode.change(on_mode, [mode, lang], [rev_group, recap_group, lang, voice, rate])
            b_rev.click(lambda: "Generating audio and video...", None, rev_status,
                        queue=False).then(
                revenge_run,
                [rev_media, rev_script, lang, voice, tts_engine, vox_ref_audio,
                 vox_ref_text, vox_retries, rate, aspect, height, rev_sub,
                 rev_blur_box, rev_sub_size, rev_sub_pos, rev_sweep, rev_bgm_file, rev_bgm_vol],
                [rev_video, rev_dl, rev_status])
            revenge_preview_inputs = [rev_media, rev_script, aspect, height, rev_sub, rev_blur_box,
                                      rev_sub_size, rev_sub_pos, rev_sweep, rev_preview_time]
            for c in (rev_media, aspect, rev_sub, rev_blur_box, rev_sub_size,
                      rev_sub_pos, rev_sweep, rev_preview_time):
                c.change(revenge_preview, revenge_preview_inputs, rev_preview,
                         show_progress="hidden", queue=True)
            rev_media.upload(revenge_preview, revenge_preview_inputs, rev_preview,
                             show_progress="hidden")
            rev_script.blur(revenge_preview, revenge_preview_inputs, rev_preview,
                            show_progress="hidden")

            b1.click(start_step1, [url, video_upload, mode, lang, model, src_lang, max_min, quality],
                     [trans_job, status1, trans_timer, b1, pdir_state, chunks_state,
                      parts_state, translated, video, dl, status2])
            trans_timer.tick(poll_step1, trans_job,
                             [pdir_state, status1, chunks_state, parts_state, trans_timer, b1],
                             show_progress="hidden")
            render_inputs = [pdir_state, translated, parts_state, mode, lang, voice, tts_engine,
                             vox_ref_audio, vox_ref_text, vox_retries, rate, workers,
                             bg_original, bg_vol, bgm_file, bgm_vol, voice_db, duck,
                             height, aspect, fps, preset, max_speed, crop, flip, zoom,
                             sub, blur_box, sub_size, sub_pos, sweep, punch, part_labels,
                             part_label_x, part_label_y, part_label_size,
                             sub_box_width, sub_box_height, extra_blur_enabled, extra_blur_x,
                             extra_blur_y, extra_blur_w, extra_blur_h, crop_l, crop_r, crop_t, crop_b]
            b2.click(render_started, None, status2, queue=False).then(
                step2, render_inputs, [video, dl, status2, final_download])
            b3.click(reset_all, pdir_state,
                     [url, pdir_state, status_fetch, status1, chunks_state, parts_state, translated,
                      pv_img, video, dl, status2, fetch_job, trans_job, fetch_timer, trans_timer, b1,
                      video_upload])

    launch_kw = {}
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working"):
        share_env = os.environ.get("GRADIO_SHARE", "true").strip().lower()
        launch_kw["share"] = share_env not in ("0", "false", "no", "off")
    ok = set(inspect.signature(demo.launch).parameters)
    lk = {k: v for k, v in launch_kw.items() if k in ok}
    demo.queue().launch(server_name="0.0.0.0", server_port=PORT, show_error=True, **lk)

def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "run" and not hasattr(args, "height"):
        args.height = 0
    try:
        args.fn(args)
    except KeyboardInterrupt:
        sys.exit("\n⛔ ရပ်လိုက်ပါပြီ")
    except Exception as ex:
        sys.exit(f"\n❌ {ex}")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        launch_ui()
    else:
        main()
