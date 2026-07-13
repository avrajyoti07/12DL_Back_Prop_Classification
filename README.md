# Backpropagation for Classification — From Scratch vs. Keras

🔗 **Repo:** [github.com/avrajyoti07/12DL_Back_Prop_Classification](https://github.com/avrajyoti07/12DL_Back_Prop_Classification)

A hand-coded implementation of **backpropagation** for a small classification network, paired with an equivalent Keras model set up for side-by-side comparison. This is the twelfth project in my Deep Learning starter phase, and the deepest dive yet into what `.fit()` is actually doing — every forward pass and every gradient update is derived and coded by hand, layer by layer.

## What's in this repo

| File | Description |
|---|---|
| `6back_prop_Classification.ipynb` | From-scratch forward propagation, backpropagation, and a full training loop |
| `6back_prop_Classification_keras.ipynb` | An equivalent Keras model, with weights manually matched to the from-scratch version's starting point, set up for comparison |
| `README.md` | You're here |

## Dataset

A tiny hand-written 4-row dataset used throughout both notebooks:

| cgpa | profile_score | placed |
|---|---|---|
| 8 | 8 | 1 |
| 7 | 9 | 1 |
| 6 | 10 | 0 |
| 5 | 5 | 0 |

Small enough to trace every single weight update by hand and watch the parameters shift after each student.

## What `6back_prop_Classification.ipynb` does

1. **Builds the toy dataset** above
2. **`initialize_parameters(layer_dims)`** — sets up a network of any depth from a list of layer sizes (here `[2, 2, 1]`: 2 inputs → 2 hidden neurons → 1 output), initializing every weight to a constant `0.1` and every bias to `0`
3. **`sigmoid(Z)`** and **`linear_forward(A_prev, W, b)`** — the core layer computation: `Z = Wᵀ·A_prev + b`, then `sigmoid(Z)`
4. **`L_layer_forward(X, parameters)`** — chains `linear_forward` across every layer to get the final prediction, also returning the hidden layer's activation for use in the backward step
5. **`update_parameters(...)`** — the hand-derived backpropagation step: applies the chain rule through both layers to compute how much every weight and bias should shift, given the current prediction error
6. **Runs one student at a time** first, printing the loss and full parameter dictionary after each individual update, to see backprop's effect directly
7. **Wraps it into a training loop** — 50 epochs over all 4 students, printing the average loss each epoch

## What `6back_prop_Classification_keras.ipynb` does

1. Builds the identical toy dataset
2. Builds a matching `keras.Sequential` model: `Dense(2, activation='sigmoid', input_dim=2)` → `Dense(1, activation='sigmoid')`
3. Inspects the model's randomly-initialized weights with `model.get_weights()`
4. **Overrides them** with `model.set_weights()`, setting every weight to `0.1` and every bias to `0` — matching the from-scratch notebook's exact starting point
5. Compiles with `Adam` (`learning_rate=0.001`) and `binary_crossentropy` loss

> This notebook currently stops right after compiling — there's no `model.fit()` call yet, so it sets the stage for a comparison but doesn't train or compare final weights against the manual version yet. See "Next steps" below.

## Concepts covered

- Forward propagation through a multi-layer network via a loop over `layer_dims`, instead of one long hard-coded expression
- Deriving and coding the actual backpropagation update rule (chain rule through sigmoid + log loss) by hand, one layer at a time
- **The symmetry problem**: initializing every weight to the exact same constant value means both hidden neurons compute identical outputs at every step — visible directly in the printed parameters, where `W1`'s two rows stay nearly identical throughout training. This is a hands-on illustration of why real networks use randomized (not constant) weight initialization
- Matching a Keras model's starting weights to a manual implementation's, to make an apples-to-apples comparison possible

## Tech stack

- Python 3
- `numpy`, `pandas`
- `tensorflow` / `keras` (for the comparison notebook)

## Getting started

**1. Clone the repo**
```bash
git clone https://github.com/avrajyoti07/12DL_Back_Prop_Classification.git
cd 12DL_Back_Prop_Classification
```

**2. Install dependencies**
```bash
pip install numpy pandas tensorflow
```

**3. Run the notebooks**
```bash
jupyter notebook 6back_prop_Classification.ipynb
jupyter notebook 6back_prop_Classification_keras.ipynb
```
Run all cells top to bottom in each.

## Results (from-scratch training loop)

With a learning rate of `0.0001` over just 4 training examples, the average loss drops gradually from **~0.710** (epoch 1) to **~0.699** (epoch 50) — modest, visible progress that's easy to trace by hand given how small the dataset and learning rate are.

## Known issue worth fixing

There's a copy-paste bug in `update_parameters()` — the line updating `b2` reads:
```python
parameters['b2'][0][0] = parameters['W2'][1][0] + (0.0001 * (y - y_hat))
```
but it should be building on `b2`'s own previous value, not `W2[1][0]`:
```python
parameters['b2'][0][0] = parameters['b2'][0][0] + (0.0001 * (y - y_hat))
```
As written, `b2` ends up shadowing `W2[1][0]`'s value at every step instead of accumulating its own small update starting from `0`. You can see this in the printed output — after just the *first* update, `b2` (`0.100084`) is already close to `W2[1][0]` (`0.10003815`) plus the tiny gradient step, rather than the near-zero value a correctly-initialized bias should have after a single, small update.

## Next steps

- [ ] Fix the `b2` update line above
- [ ] Add `model.fit()` to the Keras notebook, then compare its final learned weights against the from-scratch version's
- [ ] Break the symmetric initialization (small random weights instead of a constant `0.1`) and see how the two hidden neurons start learning different things
- [ ] Generalize `update_parameters()` to work for any `layer_dims`, instead of hard-coded indices for this specific 2-2-1 architecture
- [ ] Try a larger learning rate or more epochs to see the loss curve flatten out more clearly

## Related projects in this series

- [1. Perceptron Demo](https://github.com/avrajyoti07/1DL_Perceptron_demo)
- [2. Hand Digits Classification](https://github.com/avrajyoti07/2DL_Hand_Digits_Classification)
- [3. Activation Functions](https://github.com/avrajyoti07/3DL_Activation_Function)
- [4. Matrix Basics](https://github.com/avrajyoti07/4DL_Matrix_Basics)
- [5. Loss & Cost Functions](https://github.com/avrajyoti07/5DL_Loss_-_Cost_Function)
- [6. Gradient Descent](https://github.com/avrajyoti07/6DL_Gradient_Discent)
- [7. Perceptron Trick](https://github.com/avrajyoti07/7DL_Perceptron_Trick)
- [8. Hinge Loss Perceptron](https://github.com/avrajyoti07/8DL_Hinge_Loss_Perceptron)
- [9. Customer Churn Prediction (ANN)](https://github.com/avrajyoti07/9DL_Customer_Churn_Prediction)
- [10. MNIST Classification](https://github.com/avrajyoti07/10DL_mnist_classification)
- [11. Graduate Admission Prediction (ANN)](https://github.com/avrajyoti07/11DL_Graduate_Admission_Prediction)

## Author

Built by [avrajyoti07](https://github.com/avrajyoti07) as part of a Deep Learning learning journey.
Feel free to fork, star, or open an issue if you spot something to improve!

## License

This project is open source under the [MIT License](LICENSE).
