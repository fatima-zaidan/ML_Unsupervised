from src import preprocess, train, visualize

if __name__ == "__main__":
    print("Step 1: Preprocessing...")
    processed = preprocess.run()

    print("Step 2: Training...")
    model, clustered = train.run()

    print("Step 3: Visualization...")
    visualize.run()
