# Bag-of-Words-Text-Classification-with-a-Neural-Network
build a Bag-of-Words (BoW) text classifier for the Twitter Sentiment dataset. The classifier predicts whether a tweet expresses **positive sentiment (label 1) or negative sentiment (label 0)
# PART 1.1
# calculating the error or the learning steps (gradients)
# FORWARD PASS (Going right to make a guess)
  z2      ──▶ Filled in
  y_pred  ──▶ Filled in

# ERROR (How wrong was our guess?)
  loss    ──▶ Already given by the notebook (np.mean((y_true - y_pred) ** 2))

# BACKWARD PASS (Going left to find out what caused the error)
  d_loss  ──▶ Filled in
  d_z2    ──▶ Filled in
  d_W2    ──▶ Filled in
  d_b2    ──▶ Filled in
  d_a1    ──▶ Filled in
  d_z1    ──▶ Filled in
  d_W1    ──▶ Filled in
  d_b1    ──▶ Filled in
  
# Forward Pass Changes (z2 and y_pred)
A neural network is a chain of stations passing a number along

X (inputs) ──▶ [W1, b1] ──▶ z1 ──▶ sigmoid ──▶ a1 ──▶ [W2, b2] ──▶ z2 ──▶ sigmoid ──▶ y_pred
                                                 ▲
                                                 └─ We started here!
z2 = a1 @ W2 + b2: We Take the hidden layer's output (a1), multiplies it by the second set of weights (W2), and adds the bias (b2)
NOTE THAT: @ means matrix multiplication (multiplying grids/tables of numbers together in a structured way)
y_pred = sigmoid(z2): Squashes z2 into a number between 0 and 1 so it acts like a probability/prediction.

# Backward Pass Changes (d_loss through d_b1)

Imagine you threw a basketball and missed the hoop (y_true = 1.0, while your guess y_pred was smaller). Backpropagation is like replaying the throw in reverse to see.
1.How much you missed by (d_loss).
2.How much your wrist angle (z2), elbow (W2, b2), and legs (a1, z1, W1, b1) each contributed to missing.

loss
  │
  ▼  1. How wrong is y_pred?
d_loss = 2 * (y_pred - y_true)
  │
  ▼  2. Undo output sigmoid squash
d_z2 = d_loss * sigmoid_derivative_from_activation(y_pred)
  │
  ├──▶ d_W2 = a1.T @ d_z2                     (gradient for W2)
  ├──▶ d_b2 = np.sum(d_z2, axis=0, keepdims=True) (gradient for b2)
  │
  ▼  3. Pass blame back to hidden layer output a1
d_a1 = d_z2 @ W2.T
  │
  ▼  4. Undo hidden sigmoid squash
d_z1 = d_a1 * sigmoid_derivative_from_activation(a1)
  │
  ├──▶ d_W1 = X.T @ d_z1                      (gradient for W1)
  └──▶ d_b1 = np.sum(d_z1, axis=0, keepdims=True)  (gradient for b1)

  -->WHY did you i use .T(Transpose)Flips a grid of numbers on its side so the inner dimensions match for @ matrix multiplication.
# For example 
a1 has shape (1, 3), so a1.T has shape (3, 1)

SO basically this is how changes made effect.

Compute z2 by combining hidden activations a1 with weights W2 and bias b2, then apply sigmoid to get y_pred

Compute d_loss as the derivative of MSE with respect to y_pred to measure how y_pred affects the error

Use the chain rule and transposed matrices (.T) to send gradients backward so each weight gradient (d_W2, d_W1) matches its weight's shape.
