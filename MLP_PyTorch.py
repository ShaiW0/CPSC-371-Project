# This is an implementation of a multi-layered perceptron using PyTorch
import torch

# The symbol file to grab. This is the only symbol currently
symbol = "CNEY"

data_set = []
all_lines = []
learning_rate = 0.001
num_hidden_layers = 1
training_split = 0.8

threshold = 0.1
max_epochs = 100

# A class for the multi-layered perceptron
class MLP(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        
        # spreading out the data to help find patterns
        next_size = 16 * 2 ** num_hidden_layers
        layers = [torch.nn.Linear(input_size, next_size)]
        for i in range(num_hidden_layers):
            
            # ReLU keeps positive values and turns negative ones into 0
            layers.append(torch.nn.ReLU())
            current_size = next_size
            next_size //= 2
            layers.append(torch.nn.Linear(current_size, next_size))
            
        layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(next_size, 1))
        
        # The pipeline
        self.network = torch.nn.Sequential(*layers)
        
    # A function for performing the forward calculations
    def forward(self, x):
        return self.network(x)
        
# Retrieves the data from the file
with open(f"stock_data/{symbol.upper()}.txt", "r") as file:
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
                
# Translates the training and testing data into matrices
train_matrix = torch.tensor(training_lines, dtype = torch.float32)
test_matrix = torch.tensor(testing_lines, dtype = torch.float32)

# Separates the input and output values from the matrices
input_train_matrix = train_matrix[:,:-1]
output_train_matrix = train_matrix[:,-1].unsqueeze(1)
input_test_matrix = test_matrix[:,:-1]
output_test_matrix = test_matrix[:,-1].unsqueeze(1)

# Standardizes the input
mean = input_train_matrix.mean(dim=0, keepdim=True)
std = input_train_matrix.std(dim=0, keepdim=True).clamp(min=1e-8)
input_train_matrix = (input_train_matrix - mean) / std
input_test_matrix = (input_test_matrix - mean) / std

# Creates a data loader to load data in a set batch size
data_loader = torch.utils.data.DataLoader( 
    torch.utils.data.TensorDataset(input_train_matrix, output_train_matrix), batch_size = 32, shuffle = True
)

# Creates a model based on the size of the data
model = MLP(input_train_matrix.shape[1])

# Creates the loss function, which is a sigmoid function followed by logarithmic loss function
# called Binary Cross-Entropy
loss_function = torch.nn.BCEWithLogitsLoss()

# Creates an optimizer that updates weights and biases using something called an Adam optimization algorithm
optimizer = torch.optim.Adam(model.parameters(), learning_rate)

# The training
epoch_num = 1
average_error = 100000
while average_error > threshold and epoch_num <= max_epochs:
    model.train()
    total_error = 0.0
    
    # Grabbing 32 inputs and outputs
    for batch_inputs, batch_outputs in data_loader:
        calculated_outputs = model(batch_inputs)
        loss = loss_function(calculated_outputs, batch_outputs)
        
        # Performs backpropagation
        loss.backward()
        
        # Updates weights and biases
        optimizer.step()
        
        # Resets gradients
        optimizer.zero_grad()
        
        total_error += loss.item()
        
    average_error = total_error / len(data_loader)
    print(f"Epoch {epoch_num}: Average Loss = {average_error:.4f}")
    epoch_num += 1
    
# Testing
model.eval()

# Turns off gradient tracking
with torch.no_grad():
    outputs = model(input_test_matrix)
    
    # Tests with sigmoid function with 0.5 threshold
    predictions = (torch.sigmoid(outputs) >= 0.5).float()
    
    correct_increase = ((predictions == 1) & (output_test_matrix == 1)).sum().item()
    incorrect_increase = ((predictions == 1) & (output_test_matrix == 0)).sum().item()
    correct_decrease = ((predictions == 0) & (output_test_matrix == 0)).sum().item()
    incorrect_decrease = ((predictions == 0) & (output_test_matrix == 1)).sum().item()
    
accuracy = (correct_increase + correct_decrease) / len(output_test_matrix)
precision = correct_increase / (correct_increase + incorrect_increase + 0.000000001)
recall = correct_increase / (correct_increase + incorrect_decrease + 0.000000001)
f1 = 2 * precision * recall / (precision + recall + 0.000000001)

print(f"\nAccuracy: {accuracy}\n")
print(f"Precision: {precision}\n")
print(f"Recall: {recall}\n")
print(f"F1 score: {f1}\n")