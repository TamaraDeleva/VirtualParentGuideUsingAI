import re
import ollama
import numpy as np
import pandas as pd
import NLP
import NLP.word_dictionary
import NLP.age_months
import NLP.phrases as phrases
import NLP.text_processing as tp
from data_prepared import final_dataset, index

session_data = {
    "age": 0.0,
    "gender": 'both',
    "question": ''
}

def input_again():
    text = input()
    evaluate_session_data(text)

def evaluate_session_data(text):

    text = text.lower()
    age = None

    # query_flag = conversational_phrases(text)
    # if query_flag:
    #     input_again()
    #     return None
    #
    # for word, digit in tp.NUMBER_WORDS_TO_DIGITS.items():
    #     text = re.sub(
    #         rf'\b{word}\b',
    #         str(digit),
    #         text
    #     )

    for pattern in tp.AGE_PATTERN:
        appears = re.search(pattern, text)

        if appears:
            age = int(appears.group(1))
            unit = appears.group(2)

            if unit.startswith('week'):
                age = float(NLP.age_months.WeeksToMonths.get(str(age)))

            elif unit.startswith('year'):
                age = float(NLP.age_months.YearToMonths.get(str(age)))

            else:
                age = float(age)

            start_age, end_age = appears.span()
            text = (text[:start_age] + text[end_age:])
            break

        else:
            age = ask_age()


    words = text.split()
    problem = [
        word for word in words
        if word.lower() not in NLP.word_dictionary.STOPWORDS
    ]
    problem = " ".join(problem)
    problem = re.sub(r'\s+', ' ', problem).strip()

    session_data["question"] = problem
    session_data["age"] = age

    response = age_filtered_response()

    return response


def get_gender(string):
    gender = 'none'
    if string == 'male' or 'son' or 'boy': gender = 'male'
    elif string == 'female' or 'daughter' or 'girl': gender = 'female'
    return gender


def ask_age():
    print("How old is the child?")
    input_age = input("")
    age = filter_age(input_age)
    return float(age)


def filter_age(string):
    string = string.lower()
    age = 0

    for word, digit in tp.NUMBER_WORDS_TO_DIGITS.items():
        string = re.sub(
            rf'\b{word}\b',
            str(digit),
            string
        )

    for pattern in tp.AGE_PATTERN:
        appears = re.search(pattern, string)

        if appears:
            age = int(appears.group(1))
            unit = appears.group(2)

            if unit.startswith('week'):
                age = float(NLP.age_months.WeeksToMonths.get(str(age)))

            elif unit.startswith('year'):
                age = float(NLP.age_months.YearToMonths.get(str(age)))

            else:
                age = float(age)
    return age

def age_filtered_response():
    age = session_data["age"]
    query = session_data["question"]

    query_embedding = ollama.embeddings(
        model="nomic-embed-text",
        prompt=query
    )["embedding"]

    # query_embedding = ollama.embeddings(
    #     model="snowflake-arctic-embed",
    #     prompt=query
    # )["embedding"]
    #
    # query_embedding = ollama.embeddings(
    #     model="bge-m3",
    #     prompt=query
    # )["embedding"]
    #
    # query_embedding = ollama.embeddings(
    #     model="mxbai-embed-large",
    #     prompt=query
    # )["embedding"]

    d, i = index.search(
        np.array([query_embedding]).astype("float32"),
        k=20
    )

    results = final_dataset.iloc[i[0]]

    best_score = -999
    best_result = None

    for position, (_, row) in enumerate(results.iterrows()):

        distance = d[0][position]

        similarity_score = 1 / (1 + distance)

        age_min = row["age min (months)"]
        age_max = row["age max (months)"]

        if age < age_min:
            age_score = 0.5

        elif age <= age_max:
            age_score = 1.0

        else:
            months_late = age - age_max
            age_score = max(0, 1 - months_late * 0.05)

        final_score = similarity_score + age_score

        if final_score > best_score:
            best_score = final_score
            best_result = row

    response = (
        f"{best_result['ID']}"
        f": For a child of age " f"{best_result['age_period'].lower()}" f", it is generally expected to "
        f"{best_result['milestone'].lower()}. "
    )


    if pd.isna(best_result["warning sign"]):
        response += (
            f"This behavior is not concerning for a child of this age. "
        )
    else:
        if best_result["type of milestone"] == 'emerging':
            response += (f"This is not an alarming behaviour because it is still emerging at the ages of " 
                         f"{best_result['age_period'].lower()} and it might come later. But to ease your worries, "
                         )

    if best_result["advice"] == "":
        response += (f"It is not anything to worry about because it is considered totally normal. "
                     f"If it appears in alarming measures, the best way to deal with your concerns is "
                     f"to consult a pediatrician.")

    else:
        response += (
            f"My advice would be to {best_result['advice']}."
        )



    return response


def conversational_phrases(text):

    text = text.lower()

    if any(x in text for x in phrases.GREETING_PHRASES):
        print("Hello! How can i help you today?")
        return 1

    if any(x in text for x in phrases.GRATEFUL_PHRASES):
        print("No problem, anytime!")
        return 1

    if any(x in text for x in phrases.ENDING_PHRASES):
        print("Bye! I'm here if you need me again :)")
        return 1

    if any(x in text for x in phrases.HELP_PHRASES):
        print("Just tell me what is your concern or question.")
        return 1

    return 0