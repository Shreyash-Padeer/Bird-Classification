# bird.py should contain the all the main code for train and testing the model.  We will run bird.py 
# for training and testing in the following manner. 

# Do  not change this format.
# # Running code for training. save the model in the same directory with name "bird.pth"
# python bird.py path_to_dataset train bird.pth 

# # Running code for inference
# python bird.py path_to_dataset test bird.pth

# **Model saving and loading:**

# - After training, your code should save the model in the same directory with name **bird.pth.**
# - There is no need to do hyper-parameter search during the final training. You need to submit the model with best hyper-parameters.

# save model
# PATH = save_model_path
# torch.save(model.state_dict(), PATH)

# #Load model 
# PATH =load_model_path
# model = ModelClass()
# model.load_state_dict(torch.load(PATH))
# model.eval()

# Testing
# # Running code for inference
# python bird.py path_to_dataset test model_load_path

# During testing, your code should produce a bird.csv file with  predicted label for each image. 
# You can use the following code to do the same. Keep column head as Predicted_Label.

import sys
if __name__ == "__main__": 
    dataPath = sys.argv[1]
    trainStatus = sys.argv[2]
    modelPath = sys.argv[3] if len(sys.argv) > 3 else "default/model/path"


# import torch
# import torch.nn as nn



# class birdClassifier(nn.Module):
#     def __init__(self):
#         super(birdClassifier, self).__init__()
        
        


if trainStatus == "train":
    print("training")
else:
    print("infer")

print(f"Training: {trainStatus}")
print(f"path to dataset: {dataPath}")
print(f"path to model: {modelPath}")
