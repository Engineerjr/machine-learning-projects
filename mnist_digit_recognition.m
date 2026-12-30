%% Handwritten digit recognition with a CNN (MNIST)
% Requires: Deep Learning Toolbox
clear; clc; close all;
rng(0);                               % repeatable results

%% 1. Download and load MNIST
dataDir = fullfile(pwd, 'mnist');
XTrain = loadImages(fetchFile('train-images-idx3-ubyte', dataDir));
YTrain = loadLabels(fetchFile('train-labels-idx1-ubyte', dataDir));
XTest  = loadImages(fetchFile('t10k-images-idx3-ubyte', dataDir));
YTest  = loadLabels(fetchFile('t10k-labels-idx1-ubyte', dataDir));

% Keep the last 10,000 training images for validation
XVal = XTrain(:,:,:,50001:end);   YVal = YTrain(50001:end);
XTrain = XTrain(:,:,:,1:50000);   YTrain = YTrain(1:50000);

figure;
idx = randperm(50000, 25);
montage(XTrain(:,:,:,idx));
title('Sample training digits');

%% 2. Define the network
layers = [
    imageInputLayer([28 28 1], 'Normalization', 'none')   % pixels already in [0,1]

    convolution2dLayer(3, 8, 'Padding', 'same')    % 28x28x8
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)              % 14x14x8

    convolution2dLayer(3, 16, 'Padding', 'same')   % 14x14x16
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)              % 7x7x16

    convolution2dLayer(3, 32, 'Padding', 'same')   % 7x7x32
    batchNormalizationLayer
    reluLayer

    fullyConnectedLayer(10)                        % one score per digit
    softmaxLayer                                   % scores -> probabilities
    classificationLayer];                          % cross-entropy loss

%% 3. Train
options = trainingOptions('sgdm', ...
    'InitialLearnRate', 0.01, ...
    'MaxEpochs', 5, ...
    'MiniBatchSize', 128, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {XVal, YVal}, ...
    'ValidationFrequency', 100, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

net = trainNetwork(XTrain, YTrain, layers, options);

%% 4. Evaluate on the test set
YPred = classify(net, XTest);
fprintf('Test accuracy: %.2f%%\n', 100 * mean(YPred == YTest));

figure;
confusionchart(YTest, YPred);
title('Confusion matrix (test set)');

%% 5. Look at some mistakes
wrong = find(YPred ~= YTest);
figure;
for k = 1:min(16, numel(wrong))
    i = wrong(k);
    subplot(4, 4, k);
    imshow(XTest(:,:,1,i));
    title(sprintf('True %s, got %s', char(YTest(i)), char(YPred(i))));
end

save('digitNet.mat', 'net');

%% Local functions
function file = fetchFile(name, folder)
    file = fullfile(folder, name);
    if ~isfile(file)
        if ~isfolder(folder), mkdir(folder); end
        url = ['https://storage.googleapis.com/cvdf-datasets/mnist/' name '.gz'];
        websave([file '.gz'], url);
        gunzip([file '.gz'], folder);
    end
end

function X = loadImages(file)
    fid = fopen(file, 'r', 'b');          % IDX files are big-endian
    assert(fid > 0, 'Cannot open %s', file);
    header = fread(fid, 4, 'int32');      % magic, count, rows, cols
    pixels = fread(fid, inf, 'uint8=>single');
    fclose(fid);
    X = reshape(pixels, header(4), header(3), 1, header(2));
    X = permute(X, [2 1 3 4]) / 255;      % row-major -> column-major
end

function Y = loadLabels(file)
    fid = fopen(file, 'r', 'b');
    assert(fid > 0, 'Cannot open %s', file);
    fread(fid, 2, 'int32');               % skip magic and count
    labels = fread(fid, inf, 'uint8');
    fclose(fid);
    Y = categorical(labels, 0:9);
end
