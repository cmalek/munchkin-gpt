# Munchkin

A small GPT trained from scratch on a text corpus. This context keeps the text, the named training run, and the network distinct.

## Language

**Character corpus**:
Shakespeare's plays, one token per character.
_Avoid_: shakespeare corpus, char dataset

**BPE corpus**:
The same plays, encoded with GPT-2 byte-pair encoding.
_Avoid_: shakespeare corpus, tiktoken corpus

**Training config**:
A named choice of corpus, model shape, and training schedule. `shakespeare-char` selects the character corpus. `shakespeare` selects the BPE corpus.
_Avoid_: model definition, model config

**Model**:
The GPT network: layers, attention heads, embedding width, and context window.
_Avoid_: training config, checkpoint
