---
date: 2026-12-25
---

# Why 13 Parameters Couldn't Learn XOR Until I added ReLU

Two neural networks with identical architectures, initial parameters and optimisation settings were trained on the same dataset. One achieved 100% classification accuracy while the other converged to 50%. The only architectural diff was the presence of ReLU activation in the hidden layer.

I am going to run couple of experiments regarding this. But let's go through the setup I am going to use for this.

| Configuration | Value |
|---|---|
| Dataset | XOR truth table |
| Training examples | 4 |
| Architecture | 2-3-1 |
| Trainable parameters | 13 |
| Hidden activation | ReLU / Identity |
| Output activation | Sigmoid |
| Loss | Mean binary cross-entropy |
| Optimisation | Full-batch gradient descent |
| Learning rate | 0.1 |
| Training epochs | 1000 |
| Initialisation | Fixed, identical parameters |
| Implementation | NumPy |
| Gradient reference | PyTorch autograd |
| Training precision | FP32 |

So the parameter matrix sizes will be

```text
W1 = 2 X 3
b1 = 1 X 3
W2 = 3 X 1
b2 = 1 X 1
```

Total number of trainable parameters are 13.

Before writing the code I did forward pass and backprop back of the envelope math. So, I will be using the same weights and inputs just to have a baseline comparison.

PS: Just setting the expectations, THIS IS NOT PERFORMANCE COMPARISON.

Let's start the training the model.

Just to the sense of inputs and outputs here are the construction code.

```python
def __init__(self, relu=True):
    self.X = np.array(([0,0],[0,1],[1,0],[1,1]), dtype="float32")
    self.Y = np.array(([0],[1],[1],[0]), dtype="float32")
    self.W2 = np.array(([0.6], [-0.4], [0.8]), dtype=np.float32)
    self.b2 = np.array(([[0.1]]), dtype="float32")
    self.W1 = np.array(([0.2, -0.3, 0.5], [0.4, 0.1, -0.2]), dtype="float32")
    self.b1 = np.array(([[0.1, 0.2, -0.1]]), dtype="float32")
    self.use_relu = relu
```

Forward pass will have the intermediate intermediate activations which will be used during back propagation.

Here's the forward pass loop

```text
Z1 = XW1 + b1
H = ReLU(Z1)
Z2 = HW2 + b2
Y_cap = sigmoid(Z2)
```

By the end of the loop we get the model prediction which will be used by Loss function to calculate how far the model is from true values.

Here we are using Binary Cross-Entropy as a Loss function to calculate the gap between prediction(y_cap) and actual result(y). Here's the code implementation of Loss

```python
def BCE(y_true, y_pred):
    eps = np.float32(1e-7)
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    individual_losses = -(y_true * np.log(y_pred) + (np.float32(1.0)- y_true) * np.log(np.float32(1.0) - y_pred))
    mean_loss = np.mean(
        individual_losses
    )
    return individual_losses, mean_loss
```

Next, use that Loss to update our parameters. Before updating, we need to calculate gradient at each level. Using chain rule we therefore calculate each partial derivative of parameters in this case dl/dz2, dl/dw2, dl/db2, dl/dw1, dl/dz1, dl/db1.

Once we have all these gradients we can start updating the parameter values using the below code snippet.

```python
def update_parameters(self, gradients, learning_rate=0.1):
    dl_dw1, dl_db1, dl_dw2, dl_db2 = gradients
    self.W1 -= learning_rate * dl_dw1
    self.W2 -= learning_rate * dl_dw2
    self.b1 -= learning_rate * dl_db1
    self.b2 -= learning_rate * dl_db2
```

After 1000 iterations of forward pass and backward prop, we have following accuracy and loss.

```text
Mean Loss: 0.0270059946924448
Accuracy: 1.0
```

And the y predictions after the final iteration is

```text
[[0.01027298]
 [0.9871142 ]
 [0.98765695]
 [0.06975608]]
```

Model has rightly predicted 0,0 and 1,1 as 0 and 0,1 and 1,0 as 1.

![ReLU model over 1000 epochs: loss falls towards 0, accuracy reaches 1.0, and predictions separate towards their targets](relu-xor/probabilitiesoverepoch.png)

In the above plot we see even though my loss is dropping accuracy is 100% but there's an interesting transition in accuracy. As it's a step curve, when training started all the curves started around 0.6X. After the first iteration Sample 0 dropped below threshold and it's right to do so that's where 3/4 are above 0.5 but 1/4 is below 0.5 this makes the accuracy 75%. Around 80-100 epochs, sample 1 whose target is 1 but when it drops below 0.5 it's corrected and bounce backs that's the reason we see in accuracy graph a small dip from 0.75 to 0.5. Then we have both sample 1 and sample 2 going towards 1 and 0, 3 moving towards 0 as intended. Accuracy doesn't look at the direction of the movement, its only reference is threshold.

Now, let's do the same experiment using PyTorch.

In case of PyTorch backward pass are totally abstracted in loss.backward() call and with the below code I compared the grad values of each parameter

```python
if __name__ == "__main__":
    torchmlp = MLP()
    torch.set_printoptions(precision=8)
    z1, h, z2, y_cap = torchmlp.forward()
    loss = torchmlp.BCE_loss(y_cap)
    loss.backward()
    print(torchmlp.W1.grad)
    print(torchmlp.b1.grad)
    print(torchmlp.W2.grad)
    print(torchmlp.b2.grad)
```

```text
tensor([[0.04640925, 0.00000000, 0.06187899],[0.03499273, 0.04304538, 0.13274774]])
tensor([[ 0.05983958, -0.00895356,  0.06187899]])
tensor([[ 0.04877151], [-0.00628457],[-0.00224744]])
tensor([[0.09973263]])
```

And the difference was 2 X 10^-8 (below is 1st backward pass from Numpy implementation.

```text
(array([[0.04640925, 0.        , 0.06187901],[0.03499274, 0.04304538, 0.13274775]], dtype=float32),
array([[ 0.05983959, -0.00895356,  0.06187901]], dtype=float32),
array([[ 0.04877152],[-0.00628456],[-0.00224743]], dtype=float32),
array([[0.09973265]], dtype=float32))
```

| Parameter | Shape | Maximum absolute difference |
|---|---|---:|
| W_1 | (2, 3) | 2*10^-8 |
| b_1 | (1, 3) | 2*10^-8 |
| W_2 | (3, 1) | 1*10^-8 |
| b_2 | (1, 1) | 2*10^-8 |

This implementation was a litmus test for my implementation to know if implementation was as intended when implemented code directly from pen and paper math.

## Get rid of activation function from training:

linear function z1 = wx + b, in the previous section we tried to learn the XOR pattern by having relu activation function.

At the hidden layer if we replace z1 into z2 without activation function. Resulting equation is an affine transformation of Z1 which is

```text
Z2 = HW2 + b2
Z2 = (XW1 + b1 )W2 + b2 where H = Z1
Z2 = XW1W2 + W2b1 + b2
Z2 = X(W1W2) + (b1W2 + b2)
if we consider W_effective = W1W2 and b_effective = (W2b1 + b2)
Z2 = XW_effective + b_effective
```

This above identity function still has 13 trainable parameters but represents an affine logic function expressible using just 3 coefficients.

Now, let's train this model and make changes to the relevant code

```python
H = self.relu(z1) if self.use_relu else z1
```

Later I will introduce a feature flag to enable/disable activation function based on that feature flag.

In case of forward pass only this changes and everything else remains same. In case of backward pass we don't need to compute the derivative of ReLU if we are not implementing it. So, partial derivative ofLoss function w.r.t z1 is just partial derivate of h

```python
dl_dz1 = dl_dh
```

Let's start training this model on XOR dataset with the above changes and capture mean_loss and accuracy to demonstrate how accuracy cannot be a right measure in this case.

After 1000 epochs of training on our initial data below are our required results.

We see that even though our losses are decreasing and the mean loss is at ~0.69, our accuracy has a shift from 75%( it's when 3 our of 4 were predicted) and then with further training model concluded that at any instance of time only 2 responses can be correctly predicted.

Now, lets look at the visual story of this experiment

As we have done the affine transformation, we can see that loss started at 0.7199644 but converged at 0.69314718.

which is -log(0.5) =0.69314718.

![Model without ReLU over 1000 epochs: loss flattens near 0.693, accuracy stays at 0.5, and all predictions converge to 0.5](relu-xor/NoNonLinearLayer.png)

Accuracy is a step function that is the reason where moving target from 0.51 to 0.99 does nothing to change the accuracy because it already counted that as right. Similarly prediction from 0.92 to 0.52 will still count prediction as wrong caz we have set the threshold as 0.5.

But in practice, our linear network reached a mean BCE loss 0.6931479 matching the mathematical limit of -log(0.5) to six decimal places. Rather than failing to train, the optimiser did the smartest thing a straight line can do to XOR i.e it output 0.5 for all the inputs which caps accuracy to 50% while mathematically minimising cross-entropy penalty. Seeing the measured loss hit this exact theoretical minimum proves that no amount of extra epochs or learning-rate tuning can solve XOR without adding a non-linear activation like ReLU.

To give a sense of this practically

```text
Theoretical minimum mean BCE for affine logic = 0.6931471806
Programatically measured mean BCE = 0.6931478977

Therefore absolute difference is ~7.17 * 10^-7
```

But we haven't seen how this model will behave if given unseen data after training. Let's try that with large dataset like 200X200 input matrix with deterministic, uniformly spaced values. For the reference input generation code snippet.

```python
x1 = np.linspace(-0.5, 1.5, 200)
x2 = np.linspace(-0.5, 1.5, 200)
X1, X2 = np.meshgrid(x1, x2)
X_input = np.column_stack([X1.ravel(), X2.ravel()])
```

We will be using the same trained model but prediction will be done on this new input.

To make this experiment reproducible I am Introducing a feature flag so that we can switch between relu and without relu model.

```python
neuron = MLP(relu=True)
```

Let's run the loop again and see what prediction and model inference looks like on newly built dataset.

| Hidden activation | Mean BCE | Training accuracy |
|---|---:|---:|
| Identity | 0.693148 | 50% |
| ReLU | 0.027006 | 100% |

If we look closely at the loss progression of this model, we see that at one point loss increased slightly and decreased back which concludes that loss is not monotonically decreasing.

```text
0.027097292
0.027065579
0.027074844
```

Now we run the model again with relu=False and give the 200X200 X matrix for prediction. Below is the plot of comparing both the systems. If we see without ReLU model was able to distinguish between 1s and 0s in 2 out of 4 times. While with ReLU, model has made non-linear regions around the expected output classes.

![Decision regions: a single straight line without ReLU, and a bent band separating the XOR classes with ReLU](relu-xor/MLPReluvsNo-Relu.png)

In this case we changed the number of inputs from 4X2 to 40000 X 2 but the number of parameters were same 13. This concludes the fact that model's parameter increase isn't effected by number of inputs rather it depends on architecture of the model.

Without ReLU, loss is plateauing around 0.693 where the model predicts 0.5 everywhere because a single line cannot separate XOR. When we introduce ReLU the hidden layer bends the space enough to push the 3rd and 4th points across 0.5 so accuracy suddenly jumps from 50% to 75% and eventually to 100% while the loss drops towards 0.

Therefore, increasing the depth or width of a network composed exclusively of affine transformation cannot make its decision boundary nonlinear. Introducing nonlinear hidden activation changes the class of functions the network can represent.
