import json
import csv


def estimate_price(mileage, theta0, theta1):
    return theta0 + theta1 * mileage


def load_dataset(filename):

    mileage = []
    price = []

    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mileage.append(float(row["km"]))
            price.append(float(row["price"]))

    return mileage, price


def load_json(filename):

    with open(filename, 'r') as f:
        data = json.load(f)

    theta0 = data["theta0"]
    theta1 = data["theta1"]

    return theta0, theta1


def mean_squared_error(mileage, price, theta0, theta1):

    mean_x = sum(mileage) / len(mileage)
    std_x = (sum((x - mean_x) ** 2 for x in mileage) / len(mileage)) ** 0.5
    data_x = [(x - mean_x) / std_x for x in mileage]

    mean_y = sum(price) / len(price)
    std_y = (sum((y - mean_y) ** 2 for y in price) / len(price)) ** 0.5
    data_y = [(y - mean_y) / std_y for y in price]

    theta0 = (theta0 - mean_y + theta1 * mean_x) / std_y
    theta1 = theta1 * (std_x / std_y)

    m = len(data_x)
    total_error = 0

    for i in range(m):
        predicted_price = estimate_price(data_x[i], theta0, theta1)
        error = predicted_price - data_y[i]
        total_error += error ** 2
        # print(total_error)

    return total_error / m


if __name__ == "__main__":

    mileage, price = load_dataset('data.csv')
    theta0, theta1 = load_json('model.json')
    mse = mean_squared_error(mileage, price, theta0, theta1)
    print(f"Mean Squared Error: {mse}")
