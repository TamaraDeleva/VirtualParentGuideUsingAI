from session_inputs import evaluate_session_data

print("Ready to ask...")
user_input = input("")

query = user_input.lower()

response = evaluate_session_data(query)

if __name__ == '__main__':

    print(response)