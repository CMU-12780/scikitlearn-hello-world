# scikitlearn-hello-world

Tiny “hello world” example for supervised learning with scikit-learn:  
a decision tree that classifies fruits as **apple** or **orange** based on weight and texture.

---

## Run With Docker (Recommended)

If you just want to run the example without installing anything locally:

```bash
docker run --rm ghcr.io/cmu-12780/scikitlearn-hello-world:main
```

You should see the model's accuracy on test data, then predictions for two new fruits.

## Build and Run Locally

If that fails (e.g., tag not found), you can build the image locally:

```bash
git clone https://github.com/CMU-12780/scikitlearn-hello-world.git
cd scikitlearn-hello-world
docker build -t scikitlearn-hello-world .
docker run --rm scikitlearn-hello-world
```

## Run in GitHub Codespaces

1. Open the repo in GitHub.
2. Click the green **Code** button, choose the **Codespaces** tab, then click **Create codespace on main**.
3. Wait for the dev container to build (it uses `.devcontainer/devcontainer.json` and the `Dockerfile`).
4. In the Codespaces terminal, run:

   ```bash
   python main.py
   ```

---

## What the Example Does

1. Builds a tiny training dataset:
   - **Features:** weight (grams) and texture (smooth = 0, bumpy = 1)
   - **Labels:** 0 = apple, 1 = orange
2. Trains a `DecisionTreeClassifier` with `.fit()`.
3. Scores the model with `.score()` on labeled test fruits it never saw during training.
4. Predicts the class (and probabilities) for two new fruits with `.predict()` and `.predict_proba()`.
