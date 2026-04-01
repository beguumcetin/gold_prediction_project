import os
from Model.functions import load_and_preprocess_data, train_model, evaluate_model
file_adress = os.path.join('DataSet', 'gram_gold_10yrs.csv')
load_and_preprocess_data(file_adress)

def main():
    filepath = os.path.join('DataSet', 'gram_gold_10yrs.csv')
    X_scaled, y, X_latest_scaled = load_and_preprocess_data(filepath)
    split_index=int(len(X_scaled) * 0.8)

    X_train = X_scaled[:split_index]
    X_test = X_scaled[split_index:]
    y_train = y[:split_index]
    y_test = y[split_index:]

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")  

    model = train_model(X_train, y_train)
    mse, r2 = evaluate_model(model, X_test, y_test)
    print(f"Mean Squared Error: {mse}")
    print(f"R^2 Score: {r2}")   

    future_prediction = model.predict(X_latest_scaled)
    print(f"Predicted next closing price: {future_prediction[0]}")
if __name__ == "__main__":    main()
