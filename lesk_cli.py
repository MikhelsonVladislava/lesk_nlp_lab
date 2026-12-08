from pathlib import Path

from lesk import Lesk


def main():
    text = input("Текст: ").strip()
    token = input("Токен: ").strip().lower()
    position = input("Номер вхождения токена (с 0): ").strip()

    if not text or not token:
        print("Введи текст и целевой токен.")
        return

    try:
        position = int(position)
    except ValueError:
        print("Номер вхождения должен быть целым числом.")
        return
    if position < 0:
        print("Нумерация вхождений начинается с 0.")
        return

    stop_words_path = Path(__file__).with_name("stopwords-ru.txt")
    w = Lesk(stop_words_path=stop_words_path)
    synset = w.get_synset(text, token, position)

    if synset is None:
        print("Синсет для указанного вхождения не найден.")
        return

    print(f"id: {synset.id}")
    if synset.definition:
        print(f"Определение: {synset.definition}")
    else:
        print(f"Название: {synset.title}")

    print("Синонимы:", ", ".join(w.get_synonyms(synset)) or "—")
    print("Гиперонимы:", ", ".join(w.get_hyperonyms(synset)) or "—")
    print("Гипонимы:", ", ".join(w.get_hyponyms(synset)) or "—")


if __name__ == "__main__":
    main()
