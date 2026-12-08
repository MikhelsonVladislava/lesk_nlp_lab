from time import perf_counter

from natasha import Doc

from data_import import get_corpus
from lesk import Lesk


def get_target_position(sentence, word, token_number, segmenter):
    doc = Doc(sentence)
    doc.segment(segmenter)
    positions = [
        i for i, token in enumerate(doc.tokens)
        if token.text.lower() == word
    ]

    if len(positions) == 1:
        return 0
    if token_number in positions:
        return positions.index(token_number)
    return None


def get_sentence_contexts(dataframe):
    sentences = dataframe[["DocumentId", "SentenceId", "Sentence"]].dropna()
    sentences = sentences.drop_duplicates(subset=["DocumentId", "SentenceId"])
    sentences = sentences.sort_values("SentenceId", key=lambda ids: ids.astype(int))

    contexts = {}
    for document_id, document in sentences.groupby("DocumentId"):
        sentence_ids = document["SentenceId"].tolist()
        texts = document["Sentence"].tolist()
        for i, sentence_id in enumerate(sentence_ids):
            before = " ".join(texts[max(0, i - 2):i])
            after = " ".join(texts[i + 1:i + 3])
            contexts[document_id, sentence_id] = (before, after)
    return contexts


def main(sample_size=1500):
    dataframe = get_corpus("opencorpora-rwn.tsv")
    contexts = get_sentence_contexts(dataframe)
    dataframe = dataframe.dropna(
        subset=["Sentence", "TokenText", "TokenNumber", "RwnSynsetId"]
    )
    dataframe = dataframe.sample(frac=1, random_state=42)
    w = Lesk()

    correct = 0
    tested = 0
    skipped = 0
    started = perf_counter()

    for row in dataframe.itertuples(index=False):
        word = row.TokenText.lower()
        token_number = int(row.TokenNumber) if row.TokenNumber.isdecimal() else None
        position = get_target_position(row.Sentence, word, token_number, w.segmenter)
        if position is None:
            skipped += 1
            continue

        before, after = contexts.get((row.DocumentId, row.SentenceId), ("", ""))
        if before:
            doc = Doc(before)
            doc.segment(w.segmenter)
            position += sum(token.text.lower() == word for token in doc.tokens)

        text = " ".join(part for part in (before, row.Sentence, after) if part)
        synset = w.get_synset(text, word, position)
        predicted_id = synset.id if synset is not None else None
        correct += int(predicted_id == row.RwnSynsetId)
        tested += 1
        print(
            f"[{tested}/{sample_size}] {word}: "
            f"{predicted_id} (gold: {row.RwnSynsetId})",
            flush=True,
        )
        if tested == sample_size:
            break

    if tested != sample_size:
        raise ValueError(f"Only {tested} of {sample_size} tokens could be aligned")

    elapsed = perf_counter() - started
    print(f"Accuracy: {correct / tested:.2%} ({correct}/{tested})")
    print(f"Skipped before scoring: {skipped}")
    print(f"Time: {elapsed:.2f} s ({elapsed / tested:.2f} s/token)")


if __name__ == "__main__":
    main()
