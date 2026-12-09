% Build 4-second sliding-window EEGNet training data.
%
% Output:
%   data/processed/train_eegnet_4s_folds.mat
%   data/processed/train_info_4s_folds.csv
%
% The fold assignment is copied from the existing 10s metadata file:
%   data/processed/train_info_folds.csv
%
% This keeps the 4s model directly comparable with the current 10s EEGNet
% baseline and prevents subject leakage across folds.

clear;
clc;

scriptDir = fileparts(mfilename("fullpath"));
projectRoot = fileparts(scriptDir);

rawRoot = fullfile(projectRoot, "data", "raw", "train");
processedRoot = fullfile(projectRoot, "data", "processed");

foldCsv = fullfile(processedRoot, "train_info_folds.csv");
outMat = fullfile(processedRoot, "train_eegnet_4s_folds.mat");
outCsv = fullfile(processedRoot, "train_info_4s_folds.csv");

fs = 250;
nChans = 30;
videoSec = 50;
videosPerEmotion = 4;

windowSec = 4;
strideSec = 2;

videoSamples = videoSec * fs;
windowSamples = windowSec * fs;
strideSamples = strideSec * fs;
windowsPerVideo = floor((videoSamples - windowSamples) / strideSamples) + 1;

fprintf("Project root: %s\n", projectRoot);
fprintf("Raw root: %s\n", rawRoot);
fprintf("Output MAT: %s\n", outMat);
fprintf("Output CSV: %s\n", outCsv);
fprintf("windowSec=%d, strideSec=%d, windowSamples=%d, windowsPerVideo=%d\n", ...
    windowSec, strideSec, windowSamples, windowsPerVideo);

if ~isfile(foldCsv)
    error("Fold metadata not found: %s", foldCsv);
end

if ~isfolder(processedRoot)
    mkdir(processedRoot);
end

foldInfo = readtable(foldCsv, "TextType", "string");
requiredFoldCols = ["subject_id", "fold"];
missingFoldCols = setdiff(requiredFoldCols, string(foldInfo.Properties.VariableNames));
if ~isempty(missingFoldCols)
    error("Missing required columns in %s: %s", foldCsv, strjoin(missingFoldCols, ", "));
end

[foldSubjects, firstIdx] = unique(foldInfo.subject_id, "stable");
foldValues = foldInfo.fold(firstIdx);
foldMap = containers.Map(cellstr(foldSubjects), num2cell(foldValues));

normalFiles = dir(fullfile(rawRoot, "normal", "*.mat"));
depressionFiles = dir(fullfile(rawRoot, "depression", "*.mat"));

normalFiles = sortStructByName(normalFiles);
depressionFiles = sortStructByName(depressionFiles);

matFiles = [normalFiles; depressionFiles];
clinicalGroups = [
    repmat("normal", numel(normalFiles), 1);
    repmat("depression", numel(depressionFiles), 1)
];

if isempty(matFiles)
    error("No raw .mat files found under %s", rawRoot);
end

nSubjects = numel(matFiles);
samplesPerSubject = 2 * videosPerEmotion * windowsPerVideo;
totalSamples = nSubjects * samplesPerSubject;

fprintf("Found %d normal subjects and %d depression subjects.\n", ...
    numel(normalFiles), numel(depressionFiles));
fprintf("Expected total samples: %d subjects x %d samples = %d\n", ...
    nSubjects, samplesPerSubject, totalSamples);

X = zeros(nChans, windowSamples, 1, totalSamples, "single");
Y = zeros(totalSamples, 1);

subject_id = strings(totalSamples, 1);
clinical_group = strings(totalSamples, 1);
trial_id = zeros(totalSamples, 1);
video_id = zeros(totalSamples, 1);
window_id = zeros(totalSamples, 1);
emotion_name = strings(totalSamples, 1);
source_file = strings(totalSamples, 1);
fold = zeros(totalSamples, 1);
window_start_sec = zeros(totalSamples, 1);
window_start_sample = zeros(totalSamples, 1);
window_end_sample = zeros(totalSamples, 1);

emotionSpecs = struct( ...
    "varName", {"EEG_data_neu", "EEG_data_pos"}, ...
    "label", {0, 1}, ...
    "name", {"neutral", "positive"}, ...
    "trialOffset", {0, videosPerEmotion} ...
);

sampleIdx = 0;

for fileIdx = 1:nSubjects
    filePath = fullfile(matFiles(fileIdx).folder, matFiles(fileIdx).name);
    [~, sid, ~] = fileparts(filePath);
    groupName = clinicalGroups(fileIdx);

    if ~isKey(foldMap, sid)
        error("Subject %s is missing from fold metadata %s", sid, foldCsv);
    end
    subjectFold = foldMap(sid);

    fprintf("[%02d/%02d] %s (%s), fold=%d\n", ...
        fileIdx, nSubjects, sid, groupName, subjectFold);

    S = load(filePath);
    if ~isfield(S, "EEG_data_neu") || ~isfield(S, "EEG_data_pos")
        error("File %s must contain EEG_data_neu and EEG_data_pos.", filePath);
    end

    neu = single(S.EEG_data_neu);
    pos = single(S.EEG_data_pos);

    validateSubjectMatrix(neu, nChans, videoSamples * videosPerEmotion, filePath, "EEG_data_neu");
    validateSubjectMatrix(pos, nChans, videoSamples * videosPerEmotion, filePath, "EEG_data_pos");

    allSubjectData = [neu, pos];
    mu = mean(allSubjectData, 2);
    sigma = std(allSubjectData, 0, 2);
    sigma(sigma < eps("single")) = 1;

    neu = (neu - mu) ./ sigma;
    pos = (pos - mu) ./ sigma;

    for emotionIdx = 1:numel(emotionSpecs)
        spec = emotionSpecs(emotionIdx);
        if spec.label == 0
            eegData = neu;
        else
            eegData = pos;
        end

        for v = 1:videosPerEmotion
            videoStart = (v - 1) * videoSamples + 1;
            videoEnd = v * videoSamples;
            videoData = eegData(:, videoStart:videoEnd);
            thisTrialId = spec.trialOffset + v;

            for w = 1:windowsPerVideo
                winStart = (w - 1) * strideSamples + 1;
                winEnd = winStart + windowSamples - 1;

                sampleIdx = sampleIdx + 1;

                X(:, :, 1, sampleIdx) = videoData(:, winStart:winEnd);
                Y(sampleIdx) = spec.label;

                subject_id(sampleIdx) = sid;
                clinical_group(sampleIdx) = groupName;
                trial_id(sampleIdx) = thisTrialId;
                video_id(sampleIdx) = v;
                window_id(sampleIdx) = w;
                emotion_name(sampleIdx) = spec.name;
                source_file(sampleIdx) = filePath;
                fold(sampleIdx) = subjectFold;
                window_start_sec(sampleIdx) = (w - 1) * strideSec;
                window_start_sample(sampleIdx) = winStart;
                window_end_sample(sampleIdx) = winEnd;
            end
        end
    end
end

if sampleIdx ~= totalSamples
    error("Internal sample count mismatch: got %d, expected %d", sampleIdx, totalSamples);
end

Y_categorical = categorical(Y, [0, 1], ["neutral", "positive"]);

info = table( ...
    subject_id, ...
    clinical_group, ...
    trial_id, ...
    video_id, ...
    window_id, ...
    Y, ...
    Y_categorical, ...
    emotion_name, ...
    source_file, ...
    fold, ...
    window_start_sec, ...
    window_start_sample, ...
    window_end_sample ...
);

validateOutput(info, X, Y, nSubjects, videosPerEmotion, windowsPerVideo);

fprintf("\nSaving MAT file. This may take a moment...\n");
save(outMat, ...
    "X", ...
    "Y", ...
    "Y_categorical", ...
    "fs", ...
    "info", ...
    "nChans", ...
    "windowSamples", ...
    "windowSec", ...
    "strideSamples", ...
    "strideSec", ...
    "windowsPerVideo", ...
    "-v7.3");

writetable(info, outCsv);

fprintf("\nDone.\n");
fprintf("Saved MAT: %s\n", outMat);
fprintf("Saved CSV: %s\n", outCsv);

function files = sortStructByName(files)
    if isempty(files)
        return;
    end
    [~, order] = sort({files.name});
    files = files(order);
end

function validateSubjectMatrix(data, nChans, expectedSamples, filePath, varName)
    actualSize = size(data);
    if numel(actualSize) ~= 2 || actualSize(1) ~= nChans || actualSize(2) ~= expectedSamples
        error( ...
            "%s in %s has size %s, expected [%d %d].", ...
            varName, filePath, mat2str(actualSize), nChans, expectedSamples ...
        );
    end
end

function validateOutput(info, X, Y, nSubjects, videosPerEmotion, windowsPerVideo)
    expectedSamples = nSubjects * 2 * videosPerEmotion * windowsPerVideo;
    if size(X, 1) ~= 30 || size(X, 2) ~= 1000 || size(X, 3) ~= 1 || size(X, 4) ~= expectedSamples
        error("Unexpected X shape: %s", mat2str(size(X)));
    end

    if height(info) ~= expectedSamples || numel(Y) ~= expectedSamples
        error("Metadata/sample count mismatch.");
    end

    if sum(Y == 0) ~= expectedSamples / 2 || sum(Y == 1) ~= expectedSamples / 2
        error("Label counts are not balanced.");
    end

    G = findgroups(info.subject_id, info.trial_id);
    windowCounts = splitapply(@numel, info.window_id, G);
    if any(windowCounts ~= windowsPerVideo)
        error("Each subject/trial should have exactly %d windows.", windowsPerVideo);
    end

    fprintf("\nValidation summary:\n");
    fprintf("X shape: %s\n", mat2str(size(X)));
    fprintf("Y neutral: %d, positive: %d\n", sum(Y == 0), sum(Y == 1));
    fprintf("Subjects: %d\n", numel(unique(info.subject_id)));

    for k = 1:5
        foldMask = info.fold == k;
        fprintf("Fold %d: %d subjects, %d samples\n", ...
            k, numel(unique(info.subject_id(foldMask))), sum(foldMask));
    end
end
