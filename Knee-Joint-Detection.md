Abstract — The   aim   of   this   project   is   to   provide a convolutional  neural  network (CNN) approach in detecting knee joints in the field of radiography. This method consists of using the Osteoarthritis Initiative (OAI) database, which is available for public access at http://www.oai.ucsf.edu/. This dataset is then annotated and used to train a CNN that is capable of detecting knee joints from X-ray images with high accuracy. The larger idea is then to use the detected knee joints, crop the region of interests and feed the regions into a classifier to classify a knee either of having osteoarthritis or no. However, classification will not be part of this project.


# Introduction

The nature of many medical diagnoses is that they tend to worsen as time goes on. Furthermore, if the medical condition is left untreated it may lead way to new health concerns. Early detection of these anomalies may provide a larger option pool of treatments or prevent a serious medical issue stemming from leaving the underlying medical condition untreated. For example, knee osteoarthritis (OA), which is a degenerative type of arthritis, is a significant reason for disability in people. To make matters worse, there are limited treatment options for late-stage osteoarthritis. Thus, detecting osteoarthritis early is critical to the patient’s long- term wellbeing. Computer vision (CV) has been applied in several fields and has proven its efficiency. For example, it is well known that CV has played an important role in the development of the automotive industry. By detecting traffic signs, lanes, etc. many modern cars have become safer and more autonomous. Many of the algorithms behind the successes in the automotive industry use techniques from the field of machine learning (ML).  That is why it is important to try and apply CV and ML in the field of medicine.


# Dataset 

The OAI dataset consists of thousands of X-ray and magnetic resonance (MR) images that are available for public use. Many of the images also come with metadata, that states the condition of the knee. Using this data, it is possible to build a classifier that uses Kellgren–Lawrence (KL) grading system for knee osteoarthritis. The KL grading system has the lowest grade of zero, meaning no knee OA to all the way up to four - indicating severe knee OA. Clinically, it may be more efficient to train a classifier that is binary. This classifier would then classify everything as non-OA that is equal or less than one and as OA as everything that is equal or bigger than two.

# Training a detection algorithm 
In order to have an automatic pipeline where the end user could just provide an X-ray image and receive the diagnoses, the detection of the region of interest (ROI) must be automatic. In this case the ROI is the knee joint. CNN neural networks have shown great results in object detection. One such network is the You Only Look Once (YOLO). In this project I have used an implementation of this network by https://github.com/ultralytics/yolov5 to train a modified version of it to detect knee joints.

### Annotation process

Before any training can start, we need to have a dataset. The implementation of YOLO that I have used in this project has set a clear format how the training data must be presented. As the original dataset was not in that format, then I have provided python scripts that are capable of extracting images from the original dataset and converting them to the said format. With that in place I could start with the annotation process.
Given that I only had X-ray images of the knee I needed to annotate the images myself. One great tool for that is the [VGG Image Annotator (VIA) tool]( https://www.robots.ox.ac.uk/~vgg/software/via/) that allows the user to draw different shapes on the images to mark the ROI. This data can then be exported as a JSON file. Unfortunately, this format is not suitable with the format required by the detection algorithm. That being said I have also provided scripts to convert the and match the annotations with the images and to transform it to the specified format.
Below you can see an screenshot of the annotation process.

![Annotation process](https://user-images.githubusercontent.com/25638055/145837580-881d5cdb-413b-48be-9cce-c0923e6c5c0f.png)


# Methods and results

### Methodology 

# TODO: Fill in

### Results

# TODO: Fill in

Initial results:

![results](https://user-images.githubusercontent.com/25638055/145837854-1b097f16-e9a1-4406-8535-d56954c2faa8.png)
![val_batch2_pred](https://user-images.githubusercontent.com/25638055/145837863-50c7bb31-1b11-497a-b86a-29bdbb5e19fa.jpg)

To be continued...
