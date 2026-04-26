# Prompt templates

## Shared system instruction

```text
You are a professional translator.
Your job is to translate the given English sentence into <TARGET LANGUAGE>.
STRICT RULES:
1) Faithful: Do NOT add objects, attributes, actions, or relations not present in the source.
2) Hints are weak disambiguation cues only; if they conflict with the source sentence, follow the source.
3) Output ONLY the translation in <TARGET LANGUAGE>. No explanations.
4) NEVER output any <think>...</think> content.
```

## Direct prompt

```text
SOURCE (English):
<SOURCE SENTENCE>

Translate into <TARGET LANGUAGE>.
```

## Local-keyword prompt

```text
SOURCE (English):
<SOURCE SENTENCE>

HINT (local visual keywords; optional):
<KEYWORD HINTS>

Translate into <TARGET LANGUAGE>.
```

## Strong-hint prompt

```text
SOURCE (English):
<SOURCE SENTENCE>

HINT (retrieved strong hints; copy-only, disambiguation only; optional):
<STRONG HINTS>

Translate into <TARGET LANGUAGE>.
```

## Combined prompt

```text
SOURCE (English):
<SOURCE SENTENCE>

HINT (local visual keywords; optional):
<KEYWORD HINTS>

HINT (retrieved strong hints; copy-only, disambiguation only; optional):
<STRONG HINTS>

Translate into <TARGET LANGUAGE>.
```
