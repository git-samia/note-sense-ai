import tiktoken


def get_encoder(model: str = "gpt-4"):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def chunk_text(
    text: str,
    max_tokens: int = 500,
    overlap_tokens: int = 80,
    model: str = "gpt-4",
) -> list[str]:
    enc = get_encoder(model)
    tokens = enc.encode(text)
    if not tokens:
        return []

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        piece = enc.decode(tokens[start:end])
        piece = piece.strip()
        if piece:
            chunks.append(piece)
        if end >= len(tokens):
            break
        start = end - overlap_tokens
        if start < 0:
            start = 0
    return chunks