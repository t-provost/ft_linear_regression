import json
import os


def predict_price(mileage, theta0, theta1):
    return theta0 + (theta1 * mileage)


def load_thetas():
    model_path = "model.json"
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found.")
        return None, None

    with open(model_path, "r") as f:
        model = json.load(f)

    theta0 = model.get("theta0")
    theta1 = model.get("theta1")

    if theta0 is None or theta1 is None:
        print("Model parameters 'theta0' and 'theta1' are required.")
        return None, None

    return theta0, theta1


def main():

    theta0, theta1 = load_thetas()
    if theta0 is None or theta1 is None:
        return

    try:
        mileage = float(input("Enter the mileage of the car: "))
    except ValueError:
        print("Invalid input. Please enter a valid number for mileage.")
        return

    if mileage < 0:
        print("Mileage cannot be negative.")
        return

    price = predict_price(mileage, theta0, theta1)
    print(f"Predicted price for a car with {mileage} miles: ${price:.2f}")
    if price < 0:
        print("Warning: The predicted price is negative.")
        print("There might be an issue with the model data.")


if __name__ == "__main__":
    main()
