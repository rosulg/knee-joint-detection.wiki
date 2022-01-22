Abstract — The   aim   of   this   project   is   to   provide a convolutional  neural  network (CNN) approach in detecting knee joints in the field of radiography. This method consists of using the Osteoarthritis Initiative (OAI) database, which is available for public access at http://www.oai.ucsf.edu/. This dataset is then annotated and used to train a CNN that is capable of detecting knee joints from X-ray images with high accuracy. The larger idea is then to use the detected knee joints, crop the region of interests and feed the regions into a classifier to classify a knee either of having osteoarthritis or no. However, classification will not be part of this project.

![Detections](https://user-images.githubusercontent.com/25638055/149831126-fd856f00-6d19-4808-a2bc-a7692ec8c1f0.gif)

# Introduction

The nature of many medical diagnoses is that they tend to worsen as time goes on. Furthermore, if the medical condition is left untreated it may lead way to new health concerns. Early detection of these anomalies may provide a larger option pool of treatments or prevent a serious medical issue stemming from leaving the underlying medical condition untreated. For example, knee osteoarthritis (OA), which is a degenerative type of arthritis, is a significant reason for disability in people. To make matters worse, there are limited treatment options for late-stage osteoarthritis. Thus, detecting osteoarthritis early is critical to the patient’s long- term wellbeing. Computer vision (CV) has been applied in several fields and has proven its efficiency. For example, it is well known that CV has played an important role in the development of the automotive industry. By detecting traffic signs, lanes, etc. many modern cars have become safer and more autonomous. Many of the algorithms behind the successes in the automotive industry use techniques from the field of machine learning (ML).  That is why it is important to try and apply CV and ML in the field of medicine.

# Methodology
### Dataset 

The OAI dataset consists of thousands of X-ray and magnetic resonance (MR) images that are available for public use. Many of the images also come with metadata, that states the condition of the knee. Using this data, it is possible to build a classifier that uses Kellgren–Lawrence (KL) grading system for knee osteoarthritis. The KL grading system has the lowest grade of zero, meaning no knee OA to all the way up to four - indicating severe knee OA. Clinically, it may be more efficient to train a classifier that is binary. This classifier would then classify everything as non-OA that is equal or less than one and as OA as everything that is equal or bigger than two.

### Training a detection algorithm 
In order to have an automatic pipeline where the end user could just provide an X-ray image and receive the diagnoses, the detection of the region of interest (ROI) must be automatic. In this case the ROI is the knee joint. CNN neural networks have shown great results in object detection. One such network is the You Only Look Once (YOLO). In this project I have used an implementation of this network by https://github.com/ultralytics/yolov5 to train a modified version of it to detect knee joints.

### Annotation process

Before any training can start, we need to have a dataset. The implementation of YOLO that I have used in this project has set a clear format how the training data must be presented. As the original dataset was not in that format, then I have provided python scripts that are capable of extracting images from the original dataset and converting them to the said format. With that in place I could start with the annotation process.
Given that I only had X-ray images of the knee I needed to annotate the images myself. One great tool for that is the [VGG Image Annotator (VIA) tool]( https://www.robots.ox.ac.uk/~vgg/software/via/) that allows the user to draw different shapes on the images to mark the ROI. This data can then be exported as a JSON file. Unfortunately, this format is not suitable with the format required by the detection algorithm. That being said I have also provided scripts to convert the and match the annotations with the images and to transform it to the specified format.
Below you can see an screenshot of the annotation process.

![Annotation process](https://user-images.githubusercontent.com/25638055/145837580-881d5cdb-413b-48be-9cce-c0923e6c5c0f.png)

Part of Python script to convert exported data to the specified format

```py
    # convert to x, y to center x, y
    x, y, w, h = bbox
    bbox[0] = x + w / 2
    bbox[1] = y + h / 2

    # Normalize detection
    img = cv2.imread(img_path)
    width, height, _ = img.shape
    normalized_bbox = [round(bbox[i] / width, 5) if i % 2 == 0 else round(bbox[i] / height, 5) for i in range(len(bbox))]
```

### Training the YOLOv5 model

The [Ultralytics YOLOv5]( https://github.com/ultralytics/yolov5) repository provides multiple pretrained YOLO object detection architectures and models. The models are pretrained on the COCO dataset. As for the models, then they are suffixed with an identifier denominating the size of the network. The suffixes range from n (nano) – x (extra large).

#### Choosing the correct model

As mentioned above, the suffixes give the user an idea how large of a network the user is using. For real-time object-detection from video feeds for example you would probably gravitate towards the smaller models n (nano), s (small) as you would be more concerned about the GPU inference throughput. That being said, going with that decision you would lose accuracy as the number of trainable parameters is less than it is for the larger model. 

As for this project, the problem that I am trying to solve is not concerned about performance at all. That is why I have decided to go with the largest model – that being YOLOv5x as it would give me most trainable parameters, hence hopefully the most accurate results.

#### Training the model

In order to train the model, the repository has provided us with a Python script.

```py

python train.py --img 416 --batch 16 --epochs 150 --data dataset.yml --weights yolov5x.pt –cache

```

As we can read from the command above, the training was done for 150 epochs. Note that the input for the network has to be in the format ``CHW`` (channels, height, width). With the flag ``--img``, we have specified the height and width as 416 pixels. This means that the annotated training data has to be resized to `416x416`. In addition, with the ``--weight`` flag we set that the weights from the training on the COCO dataset are used. This way we can take advantage of transfer learning.

The training was conducted using the GPU: “NVIDIA GeForce RTX 2080 Ti”.

It should also be noted that the following data split was used:
- train - 80%
- test - 10%
- validation - 10%

#### Testing the model

The test set makes up 10% from the data available. In order to test our trained model we execute the following command:

```py
python val.py --data dataset.yml --weights our_best_weights.pt --img 416 --task test
```
Here we specify that we want to measure the accuracy of our model on the test dataset and provide our weights that we received from the previous step, which was training the model.

## Results

### Training results

Results from training:

![training](https://user-images.githubusercontent.com/25638055/149830394-31c81c12-aeb5-4c98-b0c7-47c36bba982c.png)

#### Excerpt of validation batch results

The first **four** columns display the bounding boxes obtained from the annotation process. The other half of the image are the predicted bounding boxes.

![validation-set-result](https://user-images.githubusercontent.com/25638055/149832193-ec458e3d-83f4-4623-8bc3-def5940be795.jpeg)

#### Knee joint distribution

Distribution of the knee joints in the images used for training. One remark from here is that most of the knees are at the center of the image.

![distribution-of-knee-joints](https://user-images.githubusercontent.com/25638055/149830414-93f54889-2574-49c2-aa7a-86477f634b3c.jpg)

### Test results

#### Excerpt of test batch results

The first **four** columns display the bounding boxes obtained from the annotation process. The other half of the image are the predicted bounding boxes.

![test-set-result](https://user-images.githubusercontent.com/25638055/149832182-134d56ca-7896-493f-8719-1754e62a88ff.jpeg)

##### Metrics obtained from test

**mAP@.5**: 0.995

**mAP@.5:.95**: 0.839

Total number of images: 45 

Total number of labels: 90

## Conclusion

The aim of this project was to review how computer vision and machine learning techniques can be applied in the field of medical radiography. The technique used was applying a CNN to detect knee joints from X-ray images. 


In conclusion, this project demonstrates how using computer vision and machine learning techniques in the field of radiography can lead to successful automation of various medical diagnoses pipelines. This project provided data annotations for training and weights for the YOLOv5x model that now can be used to detect knee joints from X-ray images. The mean average precision achieved (mAP) with the intersection over union cutoff at 50% was 99.5. However, mAP at ranges from 50% to 95% yielded the accuracy of **83.9%**. This most certainly can be increased with more training and data as reading from the available literature shows that an accuracy over 95% can be obtained.


<sub>Annotated dataset for training, best weights and model used can be found [here](https://drive.google.com/drive/folders/1WSK5pXRZIYQ3vZSWHsio9g25dKFBS9Br?usp=sharing)</sub>
