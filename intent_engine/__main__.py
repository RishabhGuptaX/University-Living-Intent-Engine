from .train import train_and_evaluate

if __name__ == "__main__":
    result = train_and_evaluate()
    print(result["metrics"])
