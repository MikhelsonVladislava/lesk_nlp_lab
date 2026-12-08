import razdel
from natasha import MorphVocab, Segmenter, NewsEmbedding, NewsMorphTagger, Doc
import ruwordnet
import itertools
from functools import lru_cache

class Lesk:

    def __init__(self, n=5, stop_words_path='stopwords-ru.txt'):

        self.n = n
        self.stop_words = self.load_stop_words(stop_words_path)
        self.wn = ruwordnet.RuWordNet()
        self.morph_vocab = MorphVocab()
        self.segmenter = Segmenter()
        emb = NewsEmbedding()
        self.morph_tagger = NewsMorphTagger(emb)
        self.tags = {"NOUN": "N", "VERB": "V", "ADJ": "Adj"}
        self.cached_scores = {}

    def load_stop_words(self, file):
        stop_words = []

        with open(file, mode='r', encoding='utf-8') as words_f:
            for line in words_f:
                stop_words.append(line.strip("\n"))

        return stop_words

    @lru_cache(maxsize=256)
    def get_hypos_hypers(self, token, pos):
        senses = self.wn.get_senses(token)
        data = {}

        for sense in senses:
            if pos in self.tags.keys() and sense.synset.part_of_speech != self.tags[pos]:
                continue

            synset = sense.synset
            related_synsets = synset.hyponyms + synset.hypernyms + synset.domains
            glosses = []
            for entry in [*related_synsets, synset]:
                definition = entry.definition or entry.title or ""
                glosses.append(self.prepare_full_text(definition)["lemmas"])

            data[synset.id] = glosses

        return data

    def get_synonyms(self, synset):
        return [syn.name for syn in synset.senses]

    def get_hyperonyms(self, synset):
        return [syn.title for syn in synset.hypernyms]

    def get_hyponyms(self, synset):
        return [syn.title for syn in synset.hyponyms]

    def get_synset(self, text, target_token, position):

        start_data = self.prepare(text, target_token, position)
        if not start_data:
            return None

        lemmas = start_data["lemmas"]
        target_position = start_data["target_position"]
        poss = start_data["poss"]
        synsets_combs = []
        synsets = []
        indexes = {}
        count = 0

        for i, lemma in enumerate(lemmas):
            data = self.get_hypos_hypers(lemma, poss[i])
            if data:
                synsets.append(data)
                synsets_combs.append(list(data.keys()))
                indexes[i] = count
                count += 1
            elif i == target_position:
                return None

        combinations = list(itertools.product(*synsets_combs))
        if not combinations:
            return None
        max_score = 0
        max_score_comb = combinations[0]

        for combination in combinations:
            score = 0
            for i in range(len(combination)):
                for j in range(i + 1, len(combination)):
                    i_synset = combination[i]
                    j_synset = combination[j]
                    if (i_synset, j_synset) in self.cached_scores.keys():
                        score += self.cached_scores[(i_synset, j_synset)]
                        continue

                    if (j_synset, i_synset) in self.cached_scores.keys():
                        score += self.cached_scores[(j_synset, i_synset)]
                        continue

                    i_texts = synsets[i][i_synset]
                    j_texts = synsets[j][j_synset]

                    new_pair_score = 0
                    for text0 in i_texts:
                        for text1 in j_texts:
                            new_pair_score += self.get_score_texts(tuple(text0), tuple(text1))

                    score += new_pair_score
                    self.cached_scores[(i_synset, j_synset)] = new_pair_score

            if score > max_score:
                max_score = score
                max_score_comb = combination

        return self.wn.get_synset_by_id(max_score_comb[indexes[target_position]])

    @lru_cache(maxsize=256)
    def get_score_texts(self, text_a, text_b):

        a_lemmas = list(text_a)
        b_lemmas = list(text_b)
        result = 0
        result2 = 0

        intersections = self.get_intersection(tuple(a_lemmas), tuple(b_lemmas))
        intersections2 = self.get_intersection(tuple(b_lemmas), tuple(a_lemmas))
        for element in intersections:
            result += len(element)**2

        for element in intersections2:
            result2 += len(element)**2

        return max(result, result2)

    @lru_cache(maxsize=256)
    def get_intersection(self, a_lemmas, b_lemmas):
        a_lemmas = list(a_lemmas)
        b_lemmas = list(b_lemmas)
        counter = []
        added_positions_a = set()
        added_positions_b = set()

        min_substr_len = min(len(a_lemmas), len(b_lemmas))

        if not set(a_lemmas).intersection(set(b_lemmas)):
            return []

        for k in range(min_substr_len, 0, -1):
            next_start = 0

            for i, word in enumerate(a_lemmas):
                if i < next_start or i in added_positions_a:
                    continue

                next_start = i + 1    

                for j in range(len(b_lemmas)):
                    if len(a_lemmas[i:i+k]) != len(b_lemmas[j:j+k]):
                        break

                    if j in added_positions_b:
                        continue

                    if a_lemmas[i:i+k] == b_lemmas[j:j+k]:
                        range_a = range(i, i+k)
                        range_b = range(j, j+k)
                        unique_a = not set(range_a).intersection(added_positions_a)
                        unique_b = not set(range_b).intersection(added_positions_b)
                        if unique_a and unique_b:
                            added_positions_a = added_positions_a.union(range_a)
                            added_positions_b = added_positions_b.union(range_b)
                            counter.append(list(range_a))
                            next_start = i+k
                            break

        return counter   

    @lru_cache(maxsize=256)
    def prepare_full_text(self, text):
        doc = Doc(text)
        doc.segment(self.segmenter)
        doc.tag_morph(self.morph_tagger)
        tokens = []
        lemmas = []

        for token in doc.tokens:

            token.lemmatize(self.morph_vocab)
            is_punct = token.pos == "PUNCT"
            token_text = token.text.lower()
            lemma = token.lemma
            in_dict = len(self.wn.get_senses(lemma)) > 0
            is_stop_word = lemma in self.stop_words
            is_candidate = not is_punct and in_dict and not is_stop_word
            if is_candidate:
                lemmas.append(lemma)
                tokens.append(token_text)
        return {
            "lemmas": lemmas,
            "tokens": tokens
        }

    @lru_cache(maxsize=256)
    def prepare(self, text, target_token, position):
        """ возвращает dict с леммами без стоп слов, в числе которых только слова из ruwordnet """

        doc = Doc(text)
        doc.segment(self.segmenter)
        doc.tag_morph(self.morph_tagger)
        tokens = []
        lemmas = []
        count = 0
        context_back_len = 0
        target_count = 0
        back_context_lemmas = []
        back_context_tokens = []
        back_context_poss = []
        target_pos = None
        forward_add = self.n
        start_back_context = False
        poss = []

        for token in doc.tokens:

            if count >= forward_add:
                break

            token.lemmatize(self.morph_vocab)
            is_punct = token.pos == "PUNCT"
            token_text = token.text.lower()
            lemma = token.lemma
            in_dict = len(self.wn.get_senses(lemma)) > 0
            is_stop_word = lemma in self.stop_words
            is_candidate = not is_punct and in_dict and not is_stop_word
            is_candidate_target = not is_punct and in_dict

            if target_count == position and token_text == target_token and not is_candidate_target:
                return {}

            if not start_back_context and (is_candidate or is_candidate_target):
                back_context_tokens.append(token_text)
                back_context_lemmas.append(lemma)
                back_context_poss.append(token.pos)

            if  target_count != position and token_text == target_token and not start_back_context:
                target_count += 1
                continue

            if target_count == position and token_text == target_token and not start_back_context:
                start_back_context = True
                if len(back_context_lemmas) - 1 < self.n:
                    forward_add += self.n - (len(back_context_lemmas) - 1)
                target_pos = token.pos
                continue

            if start_back_context and is_candidate:
                tokens.append(token_text)
                lemmas.append(lemma)
                poss.append(token.pos)
                count += 1

        if not start_back_context:
            return {}
        
        if len(lemmas) < self.n:
            context_back_len = 2 * self.n - len(lemmas) + 1
        else:
            context_back_len = self.n + 1

        back_context_lemmas = back_context_lemmas[- context_back_len:]
        target_position = len(back_context_lemmas) - 1
        lemmas = back_context_lemmas + lemmas
        tokens = back_context_tokens[- context_back_len:] + tokens
        poss = back_context_poss[- context_back_len:] + poss

        return {
            "tokens": tokens,
            "lemmas": lemmas,
            "poss": poss,
            "target_position": target_position,
            "target_pos": target_pos
        }