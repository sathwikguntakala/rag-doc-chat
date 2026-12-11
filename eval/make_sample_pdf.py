"""Generates eval/sample_docs/ml_handbook.pdf (a small, original 6-page ML primer)
so the evaluation is reproducible. Needs: pip install reportlab"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES = [
    ("1. Supervised Learning", [
        "Supervised learning trains a model on labeled examples, where each input is paired with the correct output. "
        "When the output is a continuous number, such as a house price, the task is called regression. "
        "When the output is one of a fixed set of categories, such as spam or not spam, the task is called classification.",
        "Data is normally divided into a training set, a validation set and a test set, often in a 70/15/15 ratio. "
        "The model learns from the training set, hyperparameters are tuned on the validation set, and the test set is kept "
        "untouched until the very end so that it gives an honest estimate of performance on unseen data.",
        "Data leakage happens when information from outside the training data, or from the test set, accidentally influences "
        "the model. For example, normalising the whole dataset before splitting lets test statistics leak into training. "
        "Leakage produces unrealistically good scores that collapse in production.",
    ]),
    ("2. Overfitting and Regularization", [
        "Overfitting occurs when a model memorises noise in the training data instead of learning the underlying pattern. "
        "The typical symptom is a very low training error combined with a much higher validation error. "
        "This gap indicates high variance.",
        "Regularization discourages overly complex models. L2 regularization, also called ridge, adds the squared size of the "
        "weights to the loss and shrinks them smoothly toward zero. L1 regularization, also called lasso, adds the absolute "
        "size of the weights and tends to push some weights to exactly zero, which produces sparse models and acts as feature selection.",
        "Other defences include dropout, which randomly switches off neurons during training, and early stopping, which halts "
        "training when validation loss stops improving. K-fold cross-validation splits the data into k parts, trains k times "
        "while holding out a different part each time, and averages the scores to give a more reliable performance estimate.",
    ]),
    ("3. Neural Networks", [
        "A neural network is built from layers of artificial neurons. Each neuron computes a weighted sum of its inputs and "
        "passes it through an activation function. The ReLU function outputs zero for negative inputs and returns the input "
        "unchanged when it is positive, which keeps training fast and reduces vanishing gradients.",
        "Training uses backpropagation: the chain rule is applied layer by layer from the output back to the input to compute "
        "the gradient of the loss with respect to every weight. Gradient descent then moves each weight a small step in the "
        "direction that reduces the loss. The Adam optimizer adapts the step size for each weight automatically.",
        "The learning rate controls the step size. If it is too high, the loss can oscillate or diverge; if it is too low, "
        "training is painfully slow. Batch size controls how many examples are used to estimate each gradient.",
    ]),
    ("4. Evaluation Metrics", [
        "Accuracy is the fraction of predictions that are correct, but it can be misleading when classes are imbalanced. "
        "If only 1 percent of transactions are fraudulent, a model that always predicts not fraud reaches 99 percent accuracy "
        "while catching no fraud at all.",
        "Precision measures how many predicted positives were truly positive. Recall measures how many actual positives the "
        "model found. The F1 score is the harmonic mean of precision and recall, so it is high only when both are high. "
        "The area under the ROC curve, AUC, summarises ranking quality across all decision thresholds.",
        "A confusion matrix is a table that counts true positives, false positives, true negatives and false negatives. "
        "It shows exactly which kinds of mistakes a classifier makes, and every metric above can be derived from it.",
    ]),
    ("5. Transformers and Embeddings", [
        "Transformers process text as a sequence of tokens. Self-attention lets every token look at every other token and "
        "assign it a weight, so the model can relate a pronoun to the noun it refers to even when they are far apart in the sentence.",
        "Because attention itself ignores word order, transformers add positional encodings to the token embeddings. "
        "Without this positional information the sentence 'dog bites man' would look identical to 'man bites dog'.",
        "An embedding maps a piece of text to a vector of numbers so that texts with similar meaning end up close together. "
        "Similarity is usually measured with cosine similarity, the cosine of the angle between two vectors. "
        "Embeddings are the foundation of semantic search and retrieval-augmented generation.",
    ]),
    ("6. Deployment and Monitoring", [
        "A trained model is usually served through a REST API. Packaging the model and its dependencies in a Docker container "
        "guarantees the same environment everywhere, which removes the classic problem of code that works on one machine "
        "and fails on another. A model registry stores versioned models together with their metrics and metadata so that a "
        "specific version can be promoted or rolled back.",
        "After release, models degrade. Data drift means the distribution of the input data changes over time; concept drift "
        "means the relationship between inputs and the correct output changes. Teams monitor input statistics, prediction "
        "distributions and latency, and set alerts when they move outside expected ranges.",
        "Before fully replacing an old model, teams run an A/B test: a fraction of live traffic is served by the new model "
        "and the business metrics of both versions are compared, which shows whether the new model is really better in practice.",
    ]),
]


def main() -> None:
    out = Path(__file__).parent / "sample_docs" / "ml_handbook.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = []
    for title, paras in PAGES:
        story.append(Paragraph(title, styles["Heading1"]))
        story.append(Spacer(1, 12))
        for p in paras:
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 10))
        story.append(PageBreak())
    SimpleDocTemplate(str(out), pagesize=A4, title="ML Handbook (sample)").build(story[:-1])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
