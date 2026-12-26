# This is an implementation of a multi-layered perceptron from scratch, using only NumPy.

import numpy as np

# The symbol file to grab. This is the only symbol currently
symbol = "CNEY"

learning_rate = 0.001
num_hidden_layers = 1
training_split = 0.8

threshold = 0.1
max_epochs = 100

# A fixed seed so every run starts from the same weights and sees the same batch order
seed = 0
rng = np.random.default_rng(seed)


# A fully connected layer: output = input @ weight.T + bias
# weight has shape (out_features, in_features), the same layout as torch.nn.Linear,
class Linear:
    def __init__(self, in_features, out_features):

        # Same default initialization as torch.nn.Linear: uniform between -1/sqrt(in) and 1/sqrt(in)
        bound = 1 / np.sqrt(in_features)
        self.weight = rng.uniform(-bound, bound, (out_features, in_features))
        self.bias = rng.uniform(-bound, bound, out_features)
        self.weight_grad = np.zeros_like(self.weight)
        self.bias_grad = np.zeros_like(self.bias)

    def forward(self, x):

        # Saved because the weight gradient needs the input that produced this output
        self.x = x
        return x @ self.weight.T + self.bias

    def backward(self, output_grad):

        # output_grad is dLoss/dOutput, with shape (batch, out_features)
        # Chain rule: dLoss/dWeight = output_grad.T @ x, and dLoss/dBias = output_grad summed over the batch
        # Gradients are added, not assigned, just like PyTorch, which is why zero_grad() exists
        self.weight_grad += output_grad.T @ self.x
        self.bias_grad += output_grad.sum(axis=0)

        # dLoss/dInput, handed to the layer before this one
        return output_grad @ self.weight


# ReLU keeps positive values and turns negative ones into 0: output = max(0, x)
class ReLU:
    def forward(self, x):

        # Saved because the gradient only flows through the values that were positive
        self.mask = x > 0
        return x * self.mask

    def backward(self, output_grad):

        # The derivative is 1 where x > 0 and 0 elsewhere. PyTorch also uses 0 at exactly x = 0,
        # so the two versions agree even on that edge case
        #Hatsune Miku; Glad you read it up to this point
        return output_grad * self.mask


# Runs layers in order, like torch.nn.Sequential
class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, output_grad):

        # Backpropagation: walk the layers in reverse, each one turning dLoss/dOutput into dLoss/dInput
        for layer in reversed(self.layers):
            output_grad = layer.backward(output_grad)
        return output_grad


# A class for the multi-layered perceptron
class MLP:
    def __init__(self, input_size):

        # spreading out the data to help find patterns
        next_size = 16 * 2 ** num_hidden_layers
        layers = [Linear(input_size, next_size)]
        for i in range(num_hidden_layers):
            layers.append(ReLU())
            current_size = next_size
            next_size //= 2
            layers.append(Linear(current_size, next_size))

        layers.append(ReLU())
        layers.append(Linear(next_size, 1))

        # The pipeline
        self.network = Sequential(*layers)

    # A function for performing the forward calculations
    def forward(self, x):
        return self.network.forward(x)

    # Lets the model be called like the PyTorch one: model(x)
    def __call__(self, x):
        return self.forward(x)

    # A function for performing the backward calculations. This is what loss.backward() does in PyTorch
    def backward(self, output_grad):
        self.network.backward(output_grad)

    # (name, value, gradient) for every weight and bias. Names match PyTorch's model.named_parameters(),
    # e.g. "network.0.weight", because the layer positions in the pipeline are the same
    def named_parameters(self):
        params = []
        for i, layer in enumerate(self.network.layers):
            if isinstance(layer, Linear):
                params.append((f"network.{i}.weight", layer.weight, layer.weight_grad))
                params.append((f"network.{i}.bias", layer.bias, layer.bias_grad))
        return params

    def parameters(self):
        return [(value, grad) for name, value, grad in self.named_parameters()]

    def zero_grad(self):
        for value, grad in self.parameters():
            grad.fill(0)


# Written as exp(-log(1 + exp(-z))) so a very negative z cannot overflow
def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


# A sigmoid function followed by logarithmic loss function called Binary Cross-Entropy,
# averaged over the batch like torch.nn.BCEWithLogitsLoss
class BCEWithLogitsLoss:
    def __call__(self, calculated_outputs, batch_outputs):
        self.calculated_outputs = calculated_outputs
        self.batch_outputs = batch_outputs
        z = calculated_outputs
        y = batch_outputs

        # -[y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z))], rearranged so a large |z| cannot overflow
        losses = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return losses.mean()

    def backward(self):

        # dLoss/dz for each raw output z is (sigmoid(z) - y) / N. This is the one worth deriving by hand:
        # the sigmoid's own derivative cancels against the log's, leaving just "prediction minus target"
        return (sigmoid(self.calculated_outputs) - self.batch_outputs) / self.calculated_outputs.size


# The same update rule as torch.optim.Adam with its default settings
class Adam:
    def __init__(self, parameters, learning_rate, betas=(0.9, 0.999), eps=1e-8):
        self.params = parameters
        self.learning_rate = learning_rate
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_num = 0

        # Running averages of each gradient (momentum) and of each squared gradient (per-weight scale)
        self.exp_avg = [np.zeros_like(value) for value, grad in parameters]
        self.exp_avg_sq = [np.zeros_like(value) for value, grad in parameters]

    # Updates weights and biases
    def step(self):
        self.step_num += 1

        # Both averages start at zero, so the early steps are scaled up to undo that bias
        bias_correction1 = 1 - self.beta1 ** self.step_num
        bias_correction2 = 1 - self.beta2 ** self.step_num
        step_size = self.learning_rate / bias_correction1

        for (value, grad), exp_avg, exp_avg_sq in zip(self.params, self.exp_avg, self.exp_avg_sq):
            exp_avg *= self.beta1
            exp_avg += (1 - self.beta1) * grad
            exp_avg_sq *= self.beta2
            exp_avg_sq += (1 - self.beta2) * grad * grad
            denom = np.sqrt(exp_avg_sq) / np.sqrt(bias_correction2) + self.eps

            # In place, so the layer's own weight array is the one that changes
            value -= step_size * exp_avg / denom

    # Resets gradients
    def zero_grad(self):
        for value, grad in self.params:
            grad.fill(0)


# Loads data in a set batch size, like torch.utils.data.DataLoader
class DataLoader:
    def __init__(self, inputs, outputs, batch_size, shuffle):
        self.inputs = inputs
        self.outputs = outputs
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        if self.shuffle:
            order = rng.permutation(len(self.inputs))
        else:
            order = np.arange(len(self.inputs))
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            yield self.inputs[batch], self.outputs[batch]

    def __len__(self):
        return int(np.ceil(len(self.inputs) / self.batch_size))

# Retrieves the data from the file and builds the same matrices as MLP_PyTorch.py
def build_matrices(file_name=f"stock_data/{symbol.upper()}.txt"):
    data_set = []
    all_lines = []
    training_lines = []
    testing_lines = []

    with open(file_name, "r") as file:
        for line in file:
            data_set.append(line)

    # Alters the data into percentage differences and splits it into training and testing lines.
    # Each line is 11 minutes of data, where the last one is to be predicted from the other 10.
    # 1 is positive, and 0 is zero or negative
    percent_list = []
    for i in range(len(data_set) - 1):
        percent_list.append((float(data_set[i+1]) - float(data_set[i])) / float(data_set[i]))
        if i >= 10:
            all_lines.append([])
            for j in range(11):
                if j != 10:
                    all_lines[i-10].append(percent_list[i-10+j])
                else:
                    if percent_list[i] > 0:
                        all_lines[i-10].append(1)
                    else:
                        all_lines[i-10].append(0)
                        
    split_point = int(len(all_lines) * training_split)                    
    training_lines = all_lines[:split_point]
    testing_lines = all_lines[split_point:]

    # Translates the training and testing data into matrices.
    # float64 rather than PyTorch's default float32, so the gradient check can resolve tiny differences
    train_matrix = np.array(training_lines, dtype=np.float64)
    test_matrix = np.array(testing_lines, dtype=np.float64)

    # Separates the input and output values from the matrices
    # ([:, -1:] keeps the column shape, the same as [:, -1].unsqueeze(1) in PyTorch)
    input_train_matrix = train_matrix[:, :-1]
    output_train_matrix = train_matrix[:, -1:]
    input_test_matrix = test_matrix[:, :-1]
    output_test_matrix = test_matrix[:, -1:]
    
    # Standardizes the input
    mean = input_train_matrix.mean()
    std = input_train_matrix.std()
    input_train_matrix = (input_train_matrix - mean) / std
    input_test_matrix = (input_test_matrix - mean) / std

    return input_train_matrix, output_train_matrix, input_test_matrix, output_test_matrix


# Which hidden values are switched on (positive) in every ReLU layer, from the last forward pass
def relu_masks(model):
    return [layer.mask.copy() for layer in model.network.layers if isinstance(layer, ReLU)]


# Compares backpropagation's gradients with numerical ones from central differences,
# (loss(w + epsilon) - loss(w - epsilon)) / (2 * epsilon), nudging one weight at a time.
#
# ReLU has a kink at 0. If nudging a weight flips any hidden value between on and off, the two losses
# sit on different sides of the kink and the numerical estimate is wrong even when backpropagation
# is right. Those weights are detected and left out of the comparison (the "Skipped" column).
#
# epsilon = 1e-4 is a trade-off: a smaller epsilon makes the loss difference so tiny that rounding
# error dominates (the unscaled first layer fails at 1e-5 for exactly this reason), while a larger one
# adds approximation error and crosses more kinks
def gradient_check(model, loss_function, inputs, outputs, epsilon=1e-4, tolerance=1e-6):

    # The analytical gradients, from backpropagation
    model.zero_grad()
    calculated_outputs = model(inputs)
    loss_function(calculated_outputs, outputs)
    model.backward(loss_function.backward())

    print(f"{'Parameter':<20}{'Shape':<12}{'Relative error':>16}{'Skipped':>10}")
    all_passed = True
    for name, value, grad in model.named_parameters():
        numerical_grad = np.zeros_like(value)
        crossed_kink = np.zeros(value.shape, dtype=bool)
        for k in range(value.size):
            original = value.flat[k]
            value.flat[k] = original + epsilon
            loss_plus = loss_function(model(inputs), outputs)
            masks_plus = relu_masks(model)
            value.flat[k] = original - epsilon
            loss_minus = loss_function(model(inputs), outputs)
            masks_minus = relu_masks(model)
            value.flat[k] = original
            numerical_grad.flat[k] = (loss_plus - loss_minus) / (2 * epsilon)
            crossed_kink.flat[k] = any((plus != minus).any() for plus, minus in zip(masks_plus, masks_minus))

        # Relative error over the whole tensor, so one near-zero gradient cannot blow the ratio up
        keep = ~crossed_kink
        relative_error = np.linalg.norm(grad[keep] - numerical_grad[keep]) / (
            np.linalg.norm(grad[keep]) + np.linalg.norm(numerical_grad[keep]) + 1e-20)
        passed = relative_error < tolerance and keep.any()
        all_passed = all_passed and passed
        print(f"{name:<20}{str(value.shape):<12}{relative_error:>16.2e}{crossed_kink.sum():>10}  "
              f"{'PASS' if passed else 'FAIL'}")

    model.zero_grad()
    return all_passed


if __name__ == "__main__":
    input_train_matrix, output_train_matrix, input_test_matrix, output_test_matrix = build_matrices()

    # Creates a data loader to load data in a set batch size
    data_loader = DataLoader(input_train_matrix, output_train_matrix, batch_size=32, shuffle=True)

    # Creates a model based on the size of the data
    model = MLP(input_train_matrix.shape[1])

    # Creates the loss function, which is a sigmoid function followed by logarithmic loss function
    # called Binary Cross-Entropy
    loss_function = BCEWithLogitsLoss()

    # Creates an optimizer that updates weights and biases using the Adam optimization algorithm
    optimizer = Adam(model.parameters(), learning_rate)

    # Checks backpropagation before trusting it to train anything
    print("Gradient check on the training set:\n")
    if gradient_check(model, loss_function, input_train_matrix, output_train_matrix):
        print("\nAll gradients match to within 1e-6.\n")
    else:
        print("\nGradient check FAILED. Fix backward() before training.\n")
        raise SystemExit(1)

    # The training
    # (There is no model.train() here: this network has no dropout, so training and testing behave the same)
    epoch_num = 1
    average_error = 100000
    while epoch_num <= max_epochs and average_error > threshold:
        total_error = 0.0

        # Grabbing 32 inputs and outputs
        for batch_inputs, batch_outputs in data_loader:
            calculated_outputs = model(batch_inputs)
            loss = loss_function(calculated_outputs, batch_outputs)

            # Performs backpropagation: the loss's gradient first, then back through every layer.
            # These two calls together are everything loss.backward() does in PyTorch
            model.backward(loss_function.backward())

            # Updates weights and biases
            optimizer.step()

            # Resets gradients
            optimizer.zero_grad()

            total_error += loss
        average_error = total_error / len(data_loader)

        print(f"Epoch {epoch_num}: Average Loss = {average_error:.4f}")
        epoch_num += 1

    # Testing
    # (NumPy has no gradient tracking, so there is nothing to turn off like torch.no_grad())
    outputs = model(input_test_matrix)

    # Tests with sigmoid function with 0.5 threshold
    predictions = (sigmoid(outputs) >= 0.5).astype(np.float64)

    correct_increase = ((predictions == 1) & (output_test_matrix == 1)).sum()
    incorrect_increase = ((predictions == 1) & (output_test_matrix == 0)).sum()
    correct_decrease = ((predictions == 0) & (output_test_matrix == 0)).sum()
    incorrect_decrease = ((predictions == 0) & (output_test_matrix == 1)).sum()

    accuracy = (correct_increase + correct_decrease) / len(output_test_matrix)
    precision = correct_increase / (correct_increase + incorrect_increase + 0.000000001)
    recall = correct_increase / (correct_increase + incorrect_decrease + 0.000000001)
    f1 = 2 * precision * recall / (precision + recall + 0.000000001)

    # The score to beat: always predicting "up"
    baseline_accuracy = output_test_matrix.mean()

    print(f"\nAccuracy: {accuracy}\n")
    print(f"Always-up baseline accuracy: {baseline_accuracy}\n")
    print(f"Precision: {precision}\n")
    print(f"Recall: {recall}\n")
    print(f"F1 score: {f1}\n")
