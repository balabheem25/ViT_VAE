# ViT_VAE
Autoencoder model to generate/reconstruct simple quadrilaterals (squares, rectangles) ; fill (filled/unfilled) images (512x512), visualizing the relations and explain  how the model learns the features using Python & XAI  [CNN_Backbone + ViT_Autoencoder +  Conditioning_Embedding + CNN_Decoder + Checkpoint saving + plots]

The data folder is only for reference about the folder structure of the data
-> Train data for training the model
-> Test data for learning
-> Validation data for Intersection over Union Error, loss. This data is not to be used for learning but only to check the reconstruction with ground truth.
