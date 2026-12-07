"""
A tiny language model trained from scratch on Wikipedia health articles.

It is a word-level n-gram model: it learns which word tends to follow the
previous few words, then writes new text one word at a time. With only 14
articles to learn from, the text is often odd or nonsensical, and sometimes
stitches together pieces of the original articles.

Needs no extra libraries (standard library only).
"""
import json
import math
import os
import pickle
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict, deque

TOPICS = [
    "First aid", "Burn (injury)", "Choking", "Cardiopulmonary resuscitation",
    "Bleeding", "Fracture", "Heat stroke", "Hypothermia",
    "Dehydration", "Asthma", "Allergy", "Fever", "Concussion", "Snakebite"
]

MODEL_FILE = "wiki_health_lm.pkl"
MODEL_VERSION = 1
ORDER = 4            # looks at up to ORDER-1 previous words. Lower = wilder text, higher = closer to Wikipedia
MAX_WORDS = 60       # stop after about this many words
MIN_WORDS = 15       # keep writing until at least this many words
TEMPERATURE = 0.8    # lower = safer and more repetitive, higher = more random

NOTICE = (
    "Written by an experimental AI language model. "
    "It can be wrong or nonsensical, so don't use it for medical decisions. "
    "In an emergency, call your local emergency number."
)

MEMORY_SIZE = 6      # how many recent prompts the bot remembers in a conversation

# --- RAG (retrieval-augmented generation) ---
# For each question, find the most relevant sentences first, then let the model write
# while leaning on those sentences, so the text stays on the question's topic.
RAG_ENABLED = True
RAG_K = 6            # how many sentences to retrieve per question
RAG_ORDER = 4        # word memory of the little model built from the retrieved sentences (3 = more mixing, more mistakes)
RAG_MIX = 0.9        # chance each word comes from the retrieved sentences (rest: the full model)
RAG_MIN_SCORE = 0.3  # ignore weak matches
RAG_TOPIC_BOOST = 4.0  # the topic word (burn, fever...) counts this many times more than other words
VERBOSE = not os.environ.get("LM_QUIET")  # set LM_QUIET=1 on a server to silence startup details


def log(message):
    if VERBOSE:
        print(message)


BOS, EOS = "<s>", "</s>"  # sentence start / end markers

SKIP_SECTIONS = {
    "references", "external links", "see also", "further reading",
    "notes", "sources", "bibliography", "citations"
}

# Words that show a question is a follow-up to the previous one ("why", "what else", "how do I stop it")
FOLLOWUP_WORDS = {
    "it", "its", "that", "this", "they", "them", "those", "these", "more", "else",
    "next", "also", "again", "then", "too", "why", "so", "further", "another",
}

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does", "did",
    "how", "what", "why", "when", "where", "who", "which", "i", "me", "my", "you",
    "your", "we", "it", "its", "of", "to", "in", "on", "for", "and", "or", "if",
    "can", "should", "could", "would", "will", "with", "at", "by", "from", "that",
    "this", "there", "about", "get", "got", "tell", "please", "someone", "person",
}


# ---------------------------------------------------------------- who the bot is
# Change these four and the bot's sense of "who it is" changes with them.
BOT_NAME = "Remy"
BOT_KIND = "a small AI language model"              # what it is
BOT_JOB = "answer first-aid and health questions"   # the work it does (must read well after "I can ...")
BOT_MADE_BY = "a student"                           # who or what made it
BOT_TOPICS = ("first aid, burns, choking, CPR, bleeding, fractures, heat stroke, hypothermia, "
              "dehydration, asthma, allergies, fever, concussion and snakebites")  # keep in sync with TOPICS

# Text about the bot, written once and kept here as a variable. The model is trained on
# this text when it starts, and it writes its answers about itself from it (nothing is
# printed straight from the variables). It is only used when someone asks about the bot
# itself, and it never gets mixed into the health answers.
# One sentence per line. A line starting with # names the group of questions that follow it.
PERSONA_TEXT = f"""
# greeting
Hello, I am {BOT_NAME}.
Hi there, I am {BOT_NAME}, and I can {BOT_JOB}.
Hello! It is nice to meet you.
Hi! I am doing well, thank you for asking.
Hello there, I am {BOT_NAME}, {BOT_KIND}.
Hi, how can I help you today?

# name
My name is {BOT_NAME}.
I am called {BOT_NAME}.
You can call me {BOT_NAME}.
My name is {BOT_NAME}, and I am {BOT_KIND}.
I am {BOT_NAME}, {BOT_KIND} made by {BOT_MADE_BY}.

# job
My job is to {BOT_JOB}.
I can {BOT_JOB}.
I was built to {BOT_JOB}.
My work is to {BOT_JOB}, and I try to keep my answers simple.
I help people by trying to {BOT_JOB}.

# kind
I am {BOT_KIND}, not a human.
I am {BOT_KIND}, which means I am a computer program and not a real person.
I do not have a body or feelings like a person, because I am {BOT_KIND}.
I am {BOT_KIND}, so I do not think or feel the way a person does.
I am {BOT_KIND}, and I can make mistakes.

# creator
I was made by {BOT_MADE_BY}.
I was created by {BOT_MADE_BY} as an AI project.
I was built and trained by {BOT_MADE_BY}.
I am {BOT_KIND} made by {BOT_MADE_BY}.

# goals
I want to share basic first-aid and health knowledge with anyone who asks.
I try to keep my answers short and easy to read.
I want to be honest that I am {BOT_KIND} made by {BOT_MADE_BY}, and that I can make mistakes.
I put safety first, so my health answers remind people to call their local emergency number.
I try to follow the conversation by remembering your last {MEMORY_SIZE} prompts.

# knowledge
I know about {BOT_TOPICS}.
You can ask me about {BOT_TOPICS}.
My knowledge covers {BOT_TOPICS}, and I will do my best to help.
Ask me about {BOT_TOPICS}, for example how to treat a burn or what causes a fever.

# how
I am sorry, but I cannot share details about how I was built or trained.
Those details are private, and I was asked not to share them.
Sharing details about my training is not something I can do, but I am happy to help with your health questions.
I am {BOT_KIND} made by {BOT_MADE_BY}, and the details of how I work are private.
How I was built is private, so I cannot answer that, but I am glad to help with something else.

# limits
I am not a doctor, and I cannot diagnose or treat anyone.
I am not a medical professional, so my answers can be wrong or nonsensical.
Please do not use anything I write to make medical decisions, because I am not a doctor.
In an emergency, call your local emergency number straight away instead of asking me.
For real health questions, a doctor or pharmacist is a better source than me.

# memory
I remember your last {MEMORY_SIZE} prompts during our conversation.
When you ask a short follow-up like why, I continue the topic from your recent prompts.
Anything older than {MEMORY_SIZE} prompts back is forgotten.
I only remember things from this conversation, not from earlier ones.
"""

PERSONA_ORDER = 6        # long memory keeps answers close to the persona text, so the facts stay right
PERSONA_MIN_WORDS = 4
PERSONA_SENTENCES = {"goals": 3, "limits": 2, "memory": 2}  # sentences per answer; others: 1

# Which questions are about the bot itself (checked in this order)
IDENTITY_PATTERNS = [
    ("creator", [
        r"\b(made|created|built|trained|designed|programmed|developed|invented) (you|u)\b",
        r"\byour (creator|maker|developer|owner|author|designer)\b",
        r"\bwho (wrote|owns) (you|u)\b",
    ]),
    ("name", [
        r"\b(your|ur) name\b",
        r"\bwho (are|r) (you|u)\b",
        r"\bwhat (are|r) (you|u) called\b",
        r"\bwhat (do|should) (i|we) call you\b",
        r"\b(introduce yourself|tell me about yourself)\b",
        r"\b(are|r) (you|u) (chatgpt|gpt|claude|gemini|llama|copilot|siri|alexa)\b",
    ]),
    ("goals", [
        r"\b(your|ur) ((main|top|biggest|real|key) )?(goals?|aims?|agendas?|missions?|objectives?|intentions?|plans?|priorities)\b",
        r"\bwhat (are|r) (you|u) (trying|aiming) to\b",
        r"\bwhat do (you|u) want\b",
        r"\bwhy (do|did) (you|u) exist\b",
    ]),
    ("job", [
        r"\bwhat (do|can) (you|u) do\b",
        r"\bwhat (are|r) (you|u) (for|used for|good for|here for|doing)\b",
        r"\b(your|ur) (job|work|purpose|role|function)\b",
        r"\bhow (can|do) (you|u) help\b",
    ]),
    ("limits", [
        r"\b(are|r) (you|u) (a |an )?(doctor|nurse|physician|medical professional|professional|expert)\b",
        r"\bcan (i|we) (trust|rely on|believe) (you|u)\b",
        r"\bshould (i|we) (listen to|trust|believe) (you|u)\b",
        r"\b(are|r) (you|u) (accurate|reliable|safe|correct|trustworthy)\b",
        r"\bhow (accurate|reliable|trustworthy) (are|r) (you|u)\b",
        r"\b(can|could) (you|u) (diagnose|prescribe)\b",
        r"\bis this (medical )?advice\b",
        r"\bdo (you|u) (make|have) mistakes\b",
    ]),
    ("how", [   # skipped if the question names a health topic
        r"\bhow (do|does|did) (you|u) (work|write|learn|speak|talk|think|answer|generate)\b",
        r"\bhow (were|are|was) (you|u) (trained|made|built|created|taught|programmed)\b",
        r"\bwhat (are|r|were) (you|u) (trained|made|built) (on|from|with|of)\b",
        r"\bwhere (do|did) (you|u) (learn|get|find|take) (your|ur|the|this)? ?(information|info|knowledge|answers|data|facts|stuff)\b",
        r"\bhow (many|much) (sentences|words|text|data|articles|parameters|training|lines|examples|pages|books)\b",
        r"\bhow (big|large|small) (are|r) (you|u)\b",
        r"\b(your|ur) (vocabulary|vocab|training|dataset|training data|sources?|parameters|architecture|version|size)\b",
        r"\bwhat (data|dataset|text|source|sources|articles) (were|was|are|is|did|do) (you|u|your|ur)\b",
        r"\bwhat (model|version|llm|system|technology) (are|r) (you|u)\b",
        r"\b(you|your|ur|u)\b.{0,40}\b(wikipedia|wiki)\b",
        r"\b(wikipedia|wiki)\b.{0,40}\b(you|your|ur|u)\b",
    ]),
    ("memory", [
        r"\b(do|did|can|will) (you|u) (remember|recall|forget)\b",
        r"\bhow (much|long|many) (do|can) (you|u) remember\b",
        r"\b(your|ur) memory\b",
    ]),
    ("knowledge", [   # only counts when no health topic is mentioned ("what do you know about burns" is a health question)
        r"\bwhat (do|can) (you|u) (know|cover)\b",
        r"\bhow much do (you|u) know\b",
        r"\bwhat (topics|subjects|things|conditions|illnesses|injuries) (do|can|are) (you|u)\b",
        r"\bwhat (can|should|could) (i|we) ask (you|u)\b",
        r"\bwhat (are|r) (you|u) good at\b",
        r"\bwhich (topics|subjects)\b",
    ]),
    ("kind", [
        r"\b(are|r) (you|u) (an? )?(ai|bot|robot|human|real|person|machine|computer|chatbot|program|alive|artificial|language model|llm)\b",
        r"\bwhat (are|r) (you|u)\b",
        r"\bwhat kind of (thing|bot|ai|program) (are|r) (you|u)\b",
    ]),
]
NEEDS_NO_TOPIC = {"knowledge", "how"}   # groups that are skipped if the question names a health topic
GREETING_PATTERNS = [
    r"^(hi|hello|hey|hiya|howdy|yo|sup)\b",
    r"^good (morning|afternoon|evening)\b",
    r"\bhow (are|r) (you|u)\b",
    r"\bhow do you do\b",
    r"\bhow'?s it going\b",
    r"\bwhat'?s up\b",
]


# ---------------------------------------------------------------- text helpers

def stem(word):
    """Very small stemmer so 'burned', 'burns' and 'burning' all match 'burn'."""
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    if word.endswith("y") and len(word) > 3:
        word = word[:-1] + "i"
    return word


TOKEN_RE = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*|[.,;:!?]")


def tokenize(text):
    return TOKEN_RE.findall(text.lower().replace("\u2019", "'"))


def case_map():
    """Words the model lowercases but that should be capitalised again (I, AI, the bot's name...)."""
    fixes = {"i": "I", "i'm": "I'm", "i'll": "I'll", "i've": "I've", "wikipedia": "Wikipedia"}
    for value in (BOT_NAME, BOT_KIND, BOT_JOB, BOT_MADE_BY, BOT_TOPICS):
        for w in re.findall(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*", value):
            if any(c.isupper() for c in w):
                fixes[w.lower()] = w
    return fixes


def detokenize(tokens, fixes=None):
    if fixes:
        tokens = [fixes.get(t, t) for t in tokens]
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)  # no space before punctuation
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text


# ---------------------------------------------------------------- downloading

def fetch_wikipedia_text(topic):
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "titles": topic,
        "redirects": 1
    })
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    headers = {
        "User-Agent": "StudentAIHealthProject/1.0 (https://example.org; student@example.org)"
    }
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            raw = response.read().decode("utf-8").strip()
            if not raw:
                return ""
            data = json.loads(raw)
            pages = data.get("query", {}).get("pages", {})
            for page_id, page_data in pages.items():
                if page_id != "-1" and "extract" in page_data:
                    return page_data["extract"]
    except Exception as e:
        print(f"Skipping '{topic}' due to network/API error: {e}")
    return ""


def parse_sentences(text):
    """Turn a Wikipedia plain-text extract into a list of sentences."""
    sentences = []
    skipping = False
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        heading = re.match(r"^(=+)\s*(.*?)\s*\1$", line)
        if heading:
            if len(heading.group(1)) == 2:
                skipping = heading.group(2).lower() in SKIP_SECTIONS
            continue
        if skipping:
            continue
        line = re.sub(r"\[.*?\]", "", line)
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", line):
            s = s.strip()
            if 20 <= len(s) <= 600:
                sentences.append(s)
    return sentences


def download_sentences():
    sentences = []
    log("Downloading health articles...")
    for topic in TOPICS:
        text = fetch_wikipedia_text(topic)
        if text:
            found = parse_sentences(text)
            sentences.extend(found)
            log(f"Loaded: {topic} ({len(found)} sentences)")
        time.sleep(0.5)
    if not sentences:
        print("No articles downloaded. Check your internet connection or VPN/DNS settings.")
    return sentences


# ---------------------------------------------------------------- the language model

def _sample(counts, temperature):
    words = list(counts)
    weights = [counts[w] ** (1 / temperature) for w in words]
    return random.choices(words, weights)[0]


def _build_tables(word_lists, order):
    table = {n: defaultdict(Counter) for n in range(1, order)}
    for words in word_lists:
        tokens = [BOS] * (order - 1) + words + [EOS]
        for i in range(order - 1, len(tokens)):
            for n in range(1, order):
                table[n][tuple(tokens[i - n:i])][tokens[i]] += 1
    return table


class NGramLM:
    def __init__(self, sentences, order=ORDER, min_len=6, retrieval=False):
        self.order = order
        # table[n][(w1..wn)] -> Counter of the words that followed those n words
        self.table = {n: defaultdict(Counter) for n in range(1, order)}
        self.freq = Counter()
        self.docs = []  # the training sentences as word lists (kept only for retrieval)

        for sentence in sentences:
            words = tokenize(sentence)
            if len(words) < min_len:
                continue
            if retrieval:
                self.docs.append(words)
            tokens = [BOS] * (order - 1) + words + [EOS]
            for i in range(order - 1, len(tokens)):
                nxt = tokens[i]
                self.freq[nxt] += 1
                for n in range(1, order):
                    self.table[n][tuple(tokens[i - n:i])][nxt] += 1

        # Map stems to the most common spelling, so "burned" finds "burn"
        best = {}
        for word, count in self.freq.items():
            if word == EOS or not word.isalpha():
                continue
            s = stem(word)
            if s not in best or count > best[s][0]:
                best[s] = (count, word)
        self.stem_map = {s: w for s, (c, w) in best.items()}

        # Words that name a topic (burn, choking, fever...) are the best starting points
        self.topic_stems = {
            stem(w) for t in TOPICS for w in re.findall(r"[a-z]+", t.lower())
            if w not in ("first", "injury")
        }

        # Search index for RAG: which sentences contain which (stemmed) words
        self.index = defaultdict(dict)
        self.doc_len = []
        for doc_id, words in enumerate(self.docs):
            terms = [stem(w) for w in words if w.isalpha() and w not in STOP_WORDS]
            self.doc_len.append(len(terms))
            for term, count in Counter(terms).items():
                self.index[term][doc_id] = count
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 1.0

    def content_words(self, question):
        """Words from the question that the model knows (stop words removed)."""
        words = [w for w in tokenize(question) if w.isalpha() and w not in STOP_WORDS]
        found = []
        for w in words:
            if w in self.freq:
                found.append(w)
            elif stem(w) in self.stem_map:
                found.append(self.stem_map[stem(w)])
        return found

    def topic_word(self, question):
        """The health topic word in the question (burn, choking, fever...), or None."""
        for w in reversed(self.content_words(question)):
            if stem(w) in self.topic_stems:
                return w
        return None

    def pick_seed(self, question):
        """Choose the word from the question the model should start writing from."""
        found = self.content_words(question)
        return self.topic_word(question) or (found[-1] if found else None)

    def retrieve(self, question, extra_words=(), boost=(), k=RAG_K):
        """Find the k sentences that best match the question (BM25 ranking). Returns [(doc_id, score)]."""
        terms = {stem(w) for w in tokenize(question) if w.isalpha() and w not in STOP_WORDS}
        terms |= {stem(w) for w in extra_words}
        boosted = {stem(w) for w in boost}
        terms |= boosted
        n_docs = len(self.docs)
        scores = defaultdict(float)
        for term in terms:
            postings = self.index.get(term)
            if not postings:
                continue
            idf = math.log(1 + (n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            weight = RAG_TOPIC_BOOST if term in boosted else 1.0
            for doc_id, tf in postings.items():
                norm = tf + 1.5 * (0.25 + 0.75 * self.doc_len[doc_id] / self.avg_len)
                scores[doc_id] += weight * idf * tf * 2.5 / norm
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(d, sc) for d, sc in ranked if sc >= RAG_MIN_SCORE]

    def local_tables(self, doc_ids, order=RAG_ORDER):
        """A tiny model trained only on the retrieved sentences."""
        return _build_tables([self.docs[d] for d in doc_ids], order)

    def _next(self, context, temperature, local=None):
        # With RAG, usually continue from the retrieved sentences...
        if local and random.random() < RAG_MIX:
            for n in range(max(local), 0, -1):
                counts = local[n].get(tuple(context[-n:]))
                if counts:
                    return _sample(counts, temperature)
        # ...otherwise use the longest context we've seen before, falling back to shorter ones
        for n in range(self.order - 1, 0, -1):
            counts = self.table[n].get(tuple(context[-n:]))
            if counts:
                return _sample(counts, temperature)
        return None

    def generate(self, seed=None, max_words=MAX_WORDS, min_words=MIN_WORDS,
                 temperature=TEMPERATURE, local=None):
        start = [BOS] * (self.order - 1)
        context = list(start)
        out = []
        if seed:
            context.append(seed)
            out.append(seed)

        while len(out) < max_words:
            nxt = self._next(context, temperature, local)
            if nxt is None:
                break
            if nxt == EOS:
                if len(out) >= min_words:
                    break
                context = list(start)  # too short, so start a new sentence
                continue
            out.append(nxt)
            context.append(nxt)

        # Finish on a full stop rather than mid-sentence where possible
        if out and out[-1] not in ".!?":
            last_end = max((i for i, t in enumerate(out) if t in ".!?"), default=-1)
            if last_end + 1 >= min_words // 2:
                out = out[: last_end + 1]
            else:
                out.append(".")
        return out


# ---------------------------------------------------------------- loading

_model_cache = None


def _read_saved():
    """Read the saved sentences. Returns None if missing, unreadable or an old format."""
    if not os.path.exists(MODEL_FILE):
        return None
    try:
        with open(MODEL_FILE, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"Could not read {MODEL_FILE}: {e}")
        return None
    if not isinstance(data, dict) or data.get("version") != MODEL_VERSION:
        print(f"{MODEL_FILE} is from an older version of this script and will be rebuilt.")
        return None
    return data["sentences"]


def load_model(retrain=False):
    """
    Load the language model once and reuse it. Articles are only downloaded if
    there is no saved file (or retrain=True). The model itself is built from the
    saved text in a moment, so changing ORDER never needs a new download.
    retrain=True downloads fresh articles and trains both models again.
    """
    global _model_cache, _persona_cache
    if _model_cache is not None and not retrain:
        return _model_cache
    if retrain:
        _persona_cache = None  # train the persona model again too

    sentences = None if retrain else _read_saved()
    if sentences is None:
        sentences = download_sentences()
        if sentences:
            with open(MODEL_FILE, "wb") as f:
                pickle.dump({"version": MODEL_VERSION, "sentences": sentences}, f)
            log(f"Saved {len(sentences)} sentences to {MODEL_FILE}.")
        elif retrain:
            sentences = _read_saved()  # download failed, keep using the old file
    if not sentences:
        return None

    _model_cache = NGramLM(sentences, order=ORDER, retrieval=True)
    log(f"Language model ready: {len(_model_cache.freq)} words known, order {_model_cache.order}.")
    load_persona()  # train on the persona text now, so it shows up at startup
    return _model_cache


def rebuild(redownload=False):
    """
    Throw away the models held in memory and train them again from scratch.
    Use this in a long-running session (notebook, web service) after changing ORDER.
    Articles are only downloaded again if redownload=True.
    Changes to the BOT_* variables or PERSONA_TEXT are read when the file is loaded,
    so for those restart the program (in a notebook: importlib.reload(wiki_health_lm)).
    """
    global _model_cache, _persona_cache
    _model_cache = None
    _persona_cache = None
    return load_model(retrain=redownload)


# ---------------------------------------------------------------- answering

_persona_cache = None


def parse_persona(text):
    """Split PERSONA_TEXT into {group: [sentences]}."""
    groups, current = defaultdict(list), None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            current = line.lstrip("#").strip().lower()
        elif current:
            groups[current].append(line)
    return groups


def load_persona():
    """Train one small language model per group of persona text (takes a moment, needs no download)."""
    global _persona_cache
    if _persona_cache is None:
        groups = parse_persona(PERSONA_TEXT)
        _persona_cache = {
            group: NGramLM(lines, order=PERSONA_ORDER, min_len=2)
            for group, lines in groups.items()
        }
        total = sum(len(lines) for lines in groups.values())
        log(f"Persona model ready: trained on {total} lines about {BOT_NAME} in {len(groups)} groups.")
    return _persona_cache


def mentions_topic(question):
    """True if the question contains a health topic word (burn, choking, fever...)."""
    topic_stems = {
        stem(w) for t in TOPICS for w in re.findall(r"[a-z]+", t.lower())
        if w not in ("first", "injury")
    }
    return any(stem(w) in topic_stems for w in re.findall(r"[a-z]+", question.lower()))


def detect_identity(question):
    """Return "creator", "name", "job", "kind", "greeting", or None if it isn't about the bot."""
    q = " ".join(re.findall(r"[a-z0-9']+", question.lower().replace("\u2019", "'")))
    for group, patterns in IDENTITY_PATTERNS:
        if group in NEEDS_NO_TOPIC and mentions_topic(q):
            continue
        if any(re.search(p, q) for p in patterns):
            return group
    # Greetings only count for short messages with no health topic, so that
    # "hi my friend is bleeding" still gets a health answer.
    if len(q.split()) <= 5 and not mentions_topic(q) and any(re.search(p, q) for p in GREETING_PATTERNS):
        return "greeting"
    return None


def persona_answer(group, temperature=0.7):
    """Have the persona model write an answer about itself."""
    lm = load_persona().get(group)
    if not lm:
        return None
    wanted = PERSONA_SENTENCES.get(group, 1)
    sentences = []
    for _ in range(wanted * 8):  # a few spare tries, so repeats can be skipped
        if len(sentences) >= wanted:
            break
        tokens = lm.generate(None, max_words=60, min_words=PERSONA_MIN_WORDS, temperature=temperature)
        sentence = detokenize(tokens, case_map())
        if sentence and sentence not in sentences:
            sentences.append(sentence)
    return " ".join(sentences)


def new_memory():
    """Create an empty memory for one conversation. Keep one per user in a multi-user service."""
    return deque(maxlen=MEMORY_SIZE)


def _remember(memory, prompt, seed, persona):
    memory.append({"prompt": prompt, "seed": seed, "persona": persona})
    while len(memory) > MEMORY_SIZE:  # also keeps plain lists to the right size
        memory.popleft() if hasattr(memory, "popleft") else memory.pop(0)


def get_response(question, max_words=MAX_WORDS, temperature=TEMPERATURE, memory=None, use_rag=None):
    """
    Write text in response to a question. Questions about the bot itself (its name, its job,
    what it is, who made it, greetings) are answered by the persona model. Everything else is
    answered by the Wikipedia model, starting from the most relevant word in the question.

    Pass memory=new_memory() (and the same object on every call of one conversation) to make the
    bot remember the last 6 prompts. A follow-up with no topic of its own ("why", "what else",
    "how do I stop it") then continues the most recent topic from those prompts.
    Without memory, every question stands alone.

    With RAG on (the default, see RAG_ENABLED), the sentences most relevant to the question are
    retrieved first and the model writes while leaning on them. use_rag=False turns it off.

    Returns a dict, so any service (web app, bot, API) can use it:
        found:       True if the question was understood (a topic word or a question about the bot)
        persona:     which kind of question about the bot it was, or None for health questions
        seed:        the word the Wikipedia model started writing from (or None)
        followup_of: the earlier prompt whose topic was reused, or None
        retrieved:   how many sentences RAG found for this question (0 if none or RAG is off)
        context:     those sentences (for debugging on your server, never send these to users)
        answer:      the generated text
        text:        ready-to-send reply (health answers also get a short notice)
    """
    result = {"found": False, "persona": None, "seed": None, "followup_of": None,
              "retrieved": 0, "context": [], "answer": "", "text": ""}

    question = (question or "").strip()
    if not question:
        result["text"] = "Please ask a question."
        return result

    group = detect_identity(question)
    answer = persona_answer(group) if group else None
    if answer:
        result.update({"found": True, "persona": group, "answer": answer, "text": answer})
        if memory is not None:
            _remember(memory, question, None, group)
        return result

    model = load_model()
    if not model:
        result["text"] = "The language model isn't available right now."
        return result

    topic = model.topic_word(question)
    content = model.content_words(question)
    seed = topic or (content[-1] if content else None)

    # A follow-up has no topic of its own: it says "it", "why", "what else", or nothing useful.
    if memory and not topic:
        words = set(re.findall(r"[a-z']+", question.lower().replace("\u2019", "'")))
        if not content or words & FOLLOWUP_WORDS:
            for entry in reversed(memory):
                if entry["seed"]:
                    seed, result["followup_of"] = entry["seed"], entry["prompt"]
                    break

    # RAG: look up the sentences that match the question (and the remembered topic), then write from them
    local = None
    if RAG_ENABLED if use_rag is None else use_rag:
        boost = [seed] if seed and stem(seed) in model.topic_stems else []  # favour sentences about the topic
        hits = model.retrieve(question, extra_words=[seed] if seed else [], boost=boost)
        if hits:
            ids = [d for d, _ in hits]
            local = model.local_tables(ids)
            result["retrieved"] = len(ids)
            result["context"] = [detokenize(model.docs[d]) for d in ids]

    answer = detokenize(model.generate(seed, max_words=max_words, temperature=temperature, local=local))
    result.update({
        "found": seed is not None,
        "seed": seed,
        "answer": answer,
        "text": f"{answer}\n\n{NOTICE}",
    })
    if memory is not None:
        _remember(memory, question, seed, None)
    return result


if __name__ == "__main__":
    # Uses the saved file if it exists. Run with --retrain to download fresh articles.
    if load_model(retrain="--retrain" in sys.argv):
        memory = new_memory()
        print(f"\nType a question or a topic word. I remember your last {MEMORY_SIZE} prompts.")
        print("Commands: /memory shows them, /forget clears them, quit exits.\n")
        while True:
            question = input("> ").strip()
            if question.lower() in ("quit", "exit", ""):
                break
            if question.lower() == "/memory":
                for n, e in enumerate(memory, 1):
                    print(f"  {n}. {e['prompt']}  (topic: {e['seed'] or '-'})")
                print()
                continue
            if question.lower() == "/forget":
                memory.clear()
                print("\nMemory cleared.\n")
                continue
            print("\n" + get_response(question, memory=memory)["text"] + "\n")
