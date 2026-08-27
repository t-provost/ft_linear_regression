import csv
import json
import matplotlib.pyplot as plt


ITERATIONS = 10000
LEARNING_RATE = 0.01


def load_dataset(filename):

    mileage = []
    price = []

    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mileage.append(float(row["km"]))
            price.append(float(row["price"]))

    return mileage, price


def estimate_price(mileage, theta0, theta1):
    return theta0 + theta1 * mileage


def train(mileage, price):

    theta0 = 0
    theta1 = 0
    tmp_theta0 = 0
    tmp_theta1 = 0

    m = len(mileage)

    for _ in range(ITERATIONS):

        sum0 = 0
        sum1 = 0

        for i in range(m):

            predicted_price = estimate_price(mileage[i], theta0, theta1)
            error = predicted_price - price[i]

            sum0 += error
            sum1 += error * mileage[i]

        tmp_theta0 = LEARNING_RATE * (1/m) * sum0
        tmp_theta1 = LEARNING_RATE * (1/m) * sum1

        theta0 = theta0 - tmp_theta0
        theta1 = theta1 - tmp_theta1

    return theta0, theta1


def linear_regression(mileage, price):

    mean_x = sum(mileage) / len(mileage)
    std_x = (sum((x - mean_x) ** 2 for x in mileage) / len(mileage)) ** 0.5
    data_x = [(x - mean_x) / std_x for x in mileage]

    mean_y = sum(price) / len(price)
    std_y = (sum((y - mean_y) ** 2 for y in price) / len(price)) ** 0.5
    data_y = [(y - mean_y) / std_y for y in price]

    theta0, theta1 = train(data_x, data_y)

    theta1 = theta1 * std_y / std_x
    theta0 = theta0 * std_y + mean_y - theta1 * mean_x

    return theta0, theta1


def save_results(theta0, theta1):
    model = {
        "theta0": theta0,
        "theta1": theta1
    }

    with open("model.json", "w") as f:
        json.dump(model, f)


def plot_data(mileage, price, theta0, theta1):

    plt.scatter(mileage, price, color='blue', label='Data Points')

    a = [min(mileage), max(mileage)]
    b = [estimate_price(xi, theta0, theta1) for xi in a]
    plt.plot(a, b, color='red', label='Regression Line')

    plt.title('Price per Mileage')
    plt.xlabel('Mileage (km)')
    plt.ylabel('Price ($)')

    plt.legend()

    plt.show()


def main():

    mileage, price = load_dataset('data.csv')
    theta0, theta1 = linear_regression(mileage, price)

    print(f"Theta0: {theta0}")
    print(f"Theta1: {theta1}")

    save_results(theta0, theta1)
    plot_data(mileage, price, theta0, theta1)


if __name__ == "__main__":
    main()
