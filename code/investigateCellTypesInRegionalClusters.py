#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 15:48:31 2025

@author: zjpeters
"""
import os

from matplotlib import pyplot as plt
import numpy as np
import sys
if os.path.exists(os.path.join("/", "home", "zjpeters", "Documents", "stanly", "code")):
    sys.path.insert(0, "/home/zjpeters/Documents/stanly/code")
else:
    sys.path.insert(0, os.path.join('C:',os.sep, 'Users','onyh19ug', 'Documents', 'STANLY','code'))
import stanly
import pandas as pd
import matplotlib.patches as mpatches
if os.path.exists(os.path.join('/', 'home', 'zjpeters', 'Documents', 'stanly', 'code')):
    stanlyLoc = os.path.join('/', 'home', 'zjpeters', 'Documents', 'stanly', 'code')
else:
    # windows workstation locations
    stanlyLoc = os.path.join('C:',os.sep, 'Users','onyh19ug', 'Documents', 'STANLY','code')
# from adjustText import adjust_text

# function to restrict cells to only those clustered to a particular label

def findRelevantClusters(processedSample, cluster_region):
    matchingClusters = np.where(processedSample['cluster_region'] == cluster_region)[0]
    clusterMask = []
    for cellIdx in range(len(processedSample['cluster_labels'])):
        # since it's possible that more than one cluster correspond to cluster of interest, use for loop
        for clusterIdx in matchingClusters:
            if processedSample['cluster_labels'][cellIdx] == clusterIdx:
                clusterMask.append(cellIdx)
    return clusterMask

# setting runtime parameters for pyplot plotting    
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Arial'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['text.usetex'] = False
plt.rcParams['svg.fonttype'] = 'none'

derivatives = os.path.join('/','home','zjpeters','Documents','sleepDepXeniumHippocampus','derivatives')
figureFolder = os.path.join('/','home','zjpeters','Documents','ovguMasters','sauvageRotationReport','figures')
rawdata = os.path.join('/','media','zjpeters','Expansion','sleepDepXenium','rawdata')
#%% put together color list

cellsOfInterest = ['CA1', 'CA2', 'CA3', 'DG', 'DG/CA4', 'astrocytes', 'endothelial', 'microglia', 'neurons', 'oligodendrocytes', 'sparse']
### uses "Normal, 12 colors" from: https://tsitsul.in/blog/coloropt/
dgColor = np.squeeze(np.array([235, 172, 35, 255]))/255
ca2Color = np.squeeze(np.array([184, 0, 88, 255]))/255
ca3Color = np.squeeze(np.array([0, 140, 249, 255]))/255
ca4dgColor = np.squeeze(np.array([0, 110, 0, 255]))/255
ca1Color = np.squeeze(np.array([0, 187, 173, 255]))/255
astColor = np.squeeze(np.array([209, 99, 230, 255]))/255
endColor = np.squeeze(np.array([178, 69, 2, 255]))/255
micColor = np.squeeze(np.array([255, 146, 135, 255]))/255
neuColor = np.squeeze(np.array([89, 84, 214, 255]))/255
oliColor = np.squeeze(np.array([0, 198, 248, 255]))/255
extraColor1 = np.squeeze(np.array([135, 133, 0, 255]))/255
extraColor2 = np.squeeze(np.array([0, 167, 108, 255]))/255
sparseColor = np.squeeze(np.array([189, 189, 189, 255]))/255

cellsOfInterestColorList = [ca1Color, ca2Color, ca3Color, dgColor, ca4dgColor, astColor, endColor, micColor, neuColor, oliColor, sparseColor]

#%% load newly processed samples and check selection

locOfTsvFile = os.path.join('/','home','zjpeters','Documents','sleepDepXeniumHippocampus', 'participants.tsv')
participants = pd.read_csv(locOfTsvFile, delimiter='\t')

experiment = {'sample-id': participants['participant_id'].to_numpy(),
                    'rotation': participants['deg_rot'].to_numpy(),
                    'experimental-group': participants['sleep_dep'].to_numpy(),
                    'flip': participants['flip'].to_numpy(),
                    'sex': participants['sex'].to_numpy()}

processedSamples = {}

for sampleIdx in range(len(experiment['sample-id'] )):
    processedSamples[sampleIdx] = stanly.loadProcessedXeniumSample(os.path.join(derivatives, f"{experiment['sample-id'][sampleIdx]}_hippocampus"))
    clusterInfo = pd.read_csv(os.path.join(derivatives, f'{processedSamples[sampleIdx]["sampleID"]}_cluster_information.csv'))
    processedSamples[sampleIdx]['cluster_labels'] = clusterInfo['cluster_labels']
    processedSamples[sampleIdx]['silhouette_values'] = clusterInfo['silhouette_values']
    processedSamples[sampleIdx]['cluster_colors'] = np.array([clusterInfo['color_r'], clusterInfo['color_g'], clusterInfo['color_b'], clusterInfo['color_alpha']]).T
    cluster_regions = pd.read_csv(os.path.join(derivatives, 'clusterAssociationCsvs', f'{processedSamples[sampleIdx]["sampleID"]}_cluster_associations_cell_types.csv'), header=None)
    processedSamples[sampleIdx]['cluster_region'] = np.squeeze(np.array(cluster_regions[1]))

#%% plot marker genes from Jyoti

sampleForDisplay = processedSamples[0]
sample = stanly.importXeniumData(os.path.join(rawdata, 'YW-1_ROI_A1'))
rotatedSample = stanly.rotateTissuePoints(sample['tissuePositionList'], sample['imageData'], 270)
#%% display overlay of "Gad1", "Sst", "Pvalb", "Gfap"

markerGeneList = ['Gad1', 'Sst', 'Pvalb', 'Gfap']

# plt.close('all')
# fig, ax = plt.subplots(1,1)
# ax.imshow(sampleForDisplay['tissueImageProcessed'], cmap='gray_r')
# for gene in range(len(markerGeneList)):
#     geneName = markerGeneList[gene]
#     geneIdx = sampleForDisplay['geneList'].index(geneName)
#     geneExp = np.squeeze(np.array(sampleForDisplay['geneMatrixLog2'][geneIdx, :].todense()))
#     geneMask = np.where(geneExp > 0)[0]
#     #, c=geneExp[geneMask]
#     ax.scatter(sampleForDisplay['processedTissuePositionList'][geneMask,0], sampleForDisplay['processedTissuePositionList'][geneMask,1], label=geneName, s=3, linewidth=0)
# plt.legend()
# plt.show()

#%% import cell boundaries

cellBoundaries = pd.read_parquet(os.path.join(rawdata, 'YW-1_ROI_A1', 'cell_boundaries.parquet'))

barcodeMask = [x in sampleForDisplay['barcodeList'] for x in cellBoundaries['cell_id']]


#%% create z-scored gene matrix and identify cell types
geneMatrixZScore = sampleForDisplay['geneMatrixLog2'].todense()
geneMatrixZScore = (geneMatrixZScore - np.mean(geneMatrixZScore, axis=0))/np.std(geneMatrixZScore, axis=0)

cellTypeGeneMatrixZScore = []
for gene in range(len(markerGeneList)):
    geneName = markerGeneList[gene]
    geneIdx = sampleForDisplay['geneList'].index(geneName)
    geneExp = np.squeeze(np.array(geneMatrixZScore[geneIdx, :]))
    cellTypeGeneMatrixZScore.append(geneExp)
cellTypeGeneMatrixZScore = np.array(cellTypeGeneMatrixZScore)

#%% associate each cell with marker gene
cellTypeAssociation = []
cellTypeColorArray = []
for i in range(cellTypeGeneMatrixZScore.shape[1]):
    maxCellType = np.argmax(cellTypeGeneMatrixZScore[:,i])
    cellTypeAssociation.append(maxCellType)
    if maxCellType == 0:
        cellTypeColorArray.append('tab:blue')
    elif maxCellType == 1:
        cellTypeColorArray.append('tab:red')
    elif maxCellType == 2:
        cellTypeColorArray.append('tab:green')
    elif maxCellType == 3:
        cellTypeColorArray.append('tab:orange')
cellTypeAssociation = np.array(cellTypeAssociation)
cellTypeColorArray = np.array(cellTypeColorArray)
#%% 
rad = np.deg2rad(270)
# create rotation matrix
rotMat = np.array([[np.cos(rad),-(np.sin(rad))],\
          [np.sin(rad),np.cos(rad)]])
origin = np.array([sample['imageData'].shape[1]/2,sample['imageData'].shape[0]/2])

rotOrigin = np.array([rotatedSample[1].shape[1]/2, rotatedSample[1].shape[0]/2])


plt.close('all')
hippocampalCellBoundaries = cellBoundaries[barcodeMask].reset_index()
fig, ax = plt.subplots(1,1, figsize=[7,3.6])
handles, labels = ax.get_legend_handles_labels()
patch = mpatches.Patch(color='tab:blue', label='Gad1')
handles.append(patch) 
# patch = mpatches.Patch(color='tab:red', label='Sst')
# handles.append(patch) 
patch = mpatches.Patch(color='tab:green', label='Pvalb')
handles.append(patch) 
patch = mpatches.Patch(color='tab:orange', label='Gfap')
handles.append(patch) 

ax.imshow(rotatedSample[1], cmap='gray_r')
axins = ax.inset_axes(
    [0.5, 0.5, 0.47, 0.47],
    xlim=(3460, 3760), ylim=(2600, 2400), xticklabels=[], yticklabels=[],xticks=[], yticks=[])
axins.imshow(rotatedSample[1], cmap='gray_r')

for idx, barcode in enumerate(sampleForDisplay['barcodeList']):
    cellBoundaryMask = np.where(hippocampalCellBoundaries['cell_id'] == barcode)[0]
    boundaryCoordinates = np.array([hippocampalCellBoundaries['vertex_x'][cellBoundaryMask], hippocampalCellBoundaries['vertex_y'][cellBoundaryMask]]).T
    centeredTP = boundaryCoordinates - origin
    tissuePointsRotate = np.matmul(centeredTP, rotMat)
    tissuePointsRotateCenter = tissuePointsRotate + rotOrigin
    ax.plot(tissuePointsRotateCenter[:,0], tissuePointsRotateCenter[:,1], c=cellTypeColorArray[idx], linewidth=0.3)
    axins.plot(tissuePointsRotateCenter[:,0], tissuePointsRotateCenter[:,1], c=cellTypeColorArray[idx], linewidth=0.3)
ax.axis([2200, 4600, 3100, 1900])
ax.set_xticks([])
ax.set_yticks([])
# inset Axes....
x1, x2, y1, y2 = -1.5, -0.9, -2.5, -1.9  # subregion of the original image

ax.indicate_inset_zoom(axins, edgecolor="black")

ax.legend(handles=handles, loc='upper left')
plt.show()

# plt.savefig(os.path.join(figureFolder, 'cell_boundaries.pdf'), bbox_inches='tight', dpi=300)
# plt.savefig(os.path.join(figureFolder, 'cell_boundaries.svg'), bbox_inches='tight', dpi=300)
# plt.savefig(os.path.join(figureFolder, 'cell_boundaries.png'), bbox_inches='tight', dpi=300)
#%% check for Fos overlap with Gad1, Gfap and Slc17a7

"""
Need to check on the cell types within the regionally defined clusters
Select for regional clusters, then plot for Gad1, Gfap, and Slc17a7

"""

def displayCellsPositiveForMarkerGenesAndSelectedGene(sampleForDisplay, geneForDisplay):
    origID = sampleForDisplay['sampleID'].split('_hippocampus')[0]
    sample = stanly.importXeniumData(os.path.join(rawdata, origID))
    rotatedSample = stanly.rotateTissuePoints(sample['tissuePositionList'], sample['imageData'], sampleForDisplay['degreesOfRotation'])
    # cellBoundaries = pd.read_parquet(os.path.join(rawdata, origID, 'cell_boundaries.parquet'))

    barcodeMask = [x in sampleForDisplay['barcodeList'] for x in sample['barcodeList']]
    geneMatrixZScore = sampleForDisplay['geneMatrixLog2'].todense()
    geneMatrixZScore = (geneMatrixZScore - np.mean(geneMatrixZScore, axis=0))/np.std(geneMatrixZScore, axis=0)
    markerGeneList = ['Slc17a7', 'Gfap', 'Gad1']
    
    cellTypeGeneMatrixZScore = []
    for gene in range(len(markerGeneList)):
        geneName = markerGeneList[gene]
        geneIdx = sampleForDisplay['geneList'].index(geneName)
        geneExp = np.squeeze(np.array(geneMatrixZScore[geneIdx, :]))
        cellTypeGeneMatrixZScore.append(geneExp)
    cellTypeGeneMatrixZScore = np.array(cellTypeGeneMatrixZScore)

    cellTypeAssociation = []
    cellTypeColorArray = []
    for i in range(cellTypeGeneMatrixZScore.shape[1]):
        maxCellType = np.argmax(cellTypeGeneMatrixZScore[:,i])
        cellTypeAssociation.append(maxCellType)
        if maxCellType == 0:
            cellTypeColorArray.append('tab:blue')
        elif maxCellType == 1:
            cellTypeColorArray.append('tab:red')
        elif maxCellType == 2:
            cellTypeColorArray.append('tab:green')
        # elif maxCellType == 3:
        #     cellTypeColorArray.append('tab:orange')
    cellTypeAssociation = np.array(cellTypeAssociation)
    cellTypeColorArray = np.array(cellTypeColorArray)
    
    geneIdx = sampleForDisplay['geneList'].index(geneForDisplay)
    geneArray = np.squeeze(np.array(sampleForDisplay['geneMatrixLog2'][geneIdx, :].todense()))
    fig, ax = plt.subplots(1,1, figsize=[7,3.6])
    handles, labels = ax.get_legend_handles_labels()
    patch = mpatches.Patch(color='tab:blue', label='Slc17a7')
    handles.append(patch) 
    patch = mpatches.Patch(color='tab:red', label='Gfap')
    handles.append(patch) 
    patch = mpatches.Patch(color='tab:green', label='Gad1')
    handles.append(patch) 
    # patch = mpatches.Patch(color='tab:orange', label='Gfap')
    # handles.append(patch) 
    print(np.sum(geneArray > 0))
    ax.imshow(rotatedSample[1], cmap='gray_r')
    coordinatesForDisplay = rotatedSample[0][barcodeMask,:]
    ax.scatter(coordinatesForDisplay[geneArray > 0,0], coordinatesForDisplay[geneArray > 0,1], c=cellTypeColorArray[geneArray > 0], linewidth=0.5, s=4)

    ax.set_xticks([])
    ax.set_yticks([])

    ax.legend(handles=handles, loc='upper left')
    plt.show()

displayCellsPositiveForMarkerGenesAndSelectedGene(sampleForDisplay, 'Fos')

#%% recreate above code but allow for masking based on cluster ID

def displayClusterCellsPositiveForMarkerGenesAndSelectedGene(sampleForDisplay, 
                                                             geneForDisplay, clusterForDisplay, displayTitle=None,
                                                             minExp=0):
    origID = sampleForDisplay['sampleID'].split('_hippocampus')[0]
    sample = stanly.importXeniumData(os.path.join(rawdata, origID))
    rotatedSample = stanly.rotateTissuePoints(sample['tissuePositionList'], sample['imageData'], sampleForDisplay['degreesOfRotation'])
    # cellBoundaries = pd.read_parquet(os.path.join(rawdata, origID, 'cell_boundaries.parquet'))

    barcodeMask = [x in sampleForDisplay['barcodeList'] for x in sample['barcodeList']]
    geneMatrixZScore = sampleForDisplay['geneMatrixLog2'].todense()
    geneMatrixZScore = (geneMatrixZScore - np.mean(geneMatrixZScore, axis=0))/np.std(geneMatrixZScore, axis=0)
    markerGeneList = ['Slc17a7', 'Gfap', 'Gad1']
    
    cellTypeGeneMatrixZScore = []
    for gene in range(len(markerGeneList)):
        geneName = markerGeneList[gene]
        geneIdx = sampleForDisplay['geneList'].index(geneName)
        geneExp = np.squeeze(np.array(geneMatrixZScore[geneIdx, :]))
        cellTypeGeneMatrixZScore.append(geneExp)
    cellTypeGeneMatrixZScore = np.array(cellTypeGeneMatrixZScore)

    cellTypeAssociation = []
    cellTypeColorArray = []
    for i in range(cellTypeGeneMatrixZScore.shape[1]):
        maxCellType = np.argmax(cellTypeGeneMatrixZScore[:,i])
        cellTypeAssociation.append(maxCellType)
        if maxCellType == 0:
            cellTypeColorArray.append('tab:blue')
        elif maxCellType == 1:
            cellTypeColorArray.append('tab:red')
        elif maxCellType == 2:
            cellTypeColorArray.append('tab:green')
        # elif maxCellType == 3:
        #     cellTypeColorArray.append('tab:orange')
    cellTypeAssociation = np.array(cellTypeAssociation)
    cellTypeColorArray = np.array(cellTypeColorArray)
    
    geneIdx = sampleForDisplay['geneList'].index(geneForDisplay)
    geneArray = np.squeeze(np.array(sampleForDisplay['geneMatrixLog2'][geneIdx, :].todense()))
    fig, ax = plt.subplots(1,1, figsize=[7,3.6])
    handles, labels = ax.get_legend_handles_labels()
    patch = mpatches.Patch(color='tab:blue', label='Slc17a7')
    handles.append(patch) 
    patch = mpatches.Patch(color='tab:red', label='Gfap')
    handles.append(patch) 
    patch = mpatches.Patch(color='tab:green', label='Gad1')
    handles.append(patch) 
    # patch = mpatches.Patch(color='tab:orange', label='Gfap')
    # handles.append(patch) 
    print(np.sum(geneArray > minExp))
    ax.imshow(rotatedSample[1], cmap='gray_r')
    coordinatesForDisplay = rotatedSample[0][barcodeMask,:]
    print(coordinatesForDisplay.shape)
    # mask data for clusters and positive cells
    maskedCoordinates = coordinatesForDisplay[geneArray > minExp, :]
    clusterList = sampleForDisplay['cluster_labels'][geneArray > minExp]
    clusterMask = np.where(clusterList == list(sampleForDisplay['cluster_region']).index(clusterForDisplay))[0]
    maskedCoordinates = maskedCoordinates[clusterMask, :]
    
    maskedColors = cellTypeColorArray[geneArray > minExp]
    maskedColors = maskedColors[clusterMask]
    ax.scatter(maskedCoordinates[:,0], maskedCoordinates[:,1], c=maskedColors, linewidth=0.5, s=4)

    ax.set_xticks([])
    ax.set_yticks([])

    ax.legend(handles=handles, loc='upper left')
    if displayTitle == None:
        plt.title(f"{sampleForDisplay['sampleID']} cells positive for\n {geneForDisplay} in cluster {clusterForDisplay}")
    else:
        plt.title(f"{displayTitle} cells positive for\n {geneForDisplay} in cluster {clusterForDisplay}")
    plt.show()

displayClusterCellsPositiveForMarkerGenesAndSelectedGene(sampleForDisplay, 'Fos', 'DG')

#%% loop over all samples and display expression of Fos in CA2
nsdN = 0
sdN = 0
plt.close('all')
for sampleIdx in range(len(processedSamples)):
    if experiment['experimental-group'][sampleIdx] == 0:
        sdStatus = f'NSD-{nsdN}'
        nsdN += 1
    elif experiment['experimental-group'][sampleIdx] == 1:
        sdStatus = f'SD-{sdN}'
        sdN += 1
    # displayClusterCellsPositiveForMarkerGenesAndSelectedGene(processedSamples[sampleIdx], 'Wfs1', 'CA2', sdStatus, minExp=1)
    displayClusterCellsPositiveForMarkerGenesAndSelectedGene(processedSamples[sampleIdx], 'Fos', 'CA2', sdStatus, minExp=1)
    
#%% recreate same script but just to display which cells of a given cluster are positive for which markers
def displayClusterPositiveForMarkerGenesAndSelectedGene(sampleForDisplay, 
                                                             clusterForDisplay, displayTitle=None,
                                                             minExp=0):
    origID = sampleForDisplay['sampleID'].split('_hippocampus')[0]
    sample = stanly.importXeniumData(os.path.join(rawdata, origID))
    rotatedSample = stanly.rotateTissuePoints(sample['tissuePositionList'], sample['imageData'], sampleForDisplay['degreesOfRotation'])
    # cellBoundaries = pd.read_parquet(os.path.join(rawdata, origID, 'cell_boundaries.parquet'))

    barcodeMask = [x in sampleForDisplay['barcodeList'] for x in sample['barcodeList']]
    geneMatrixZScore = sampleForDisplay['geneMatrixLog2'].todense()
    geneMatrixZScore = (geneMatrixZScore - np.mean(geneMatrixZScore, axis=0))/np.std(geneMatrixZScore, axis=0)
    markerGeneList = ['Slc17a7', 'Gfap', 'Gad1']
    
    cellTypeGeneMatrixZScore = []
    for gene in range(len(markerGeneList)):
        geneName = markerGeneList[gene]
        geneIdx = sampleForDisplay['geneList'].index(geneName)
        geneExp = np.squeeze(np.array(geneMatrixZScore[geneIdx, :]))
        cellTypeGeneMatrixZScore.append(geneExp)
    cellTypeGeneMatrixZScore = np.array(cellTypeGeneMatrixZScore)

    cellTypeAssociation = []
    cellTypeColorArray = []
    for i in range(cellTypeGeneMatrixZScore.shape[1]):
        maxCellType = np.argmax(cellTypeGeneMatrixZScore[:,i])
        cellTypeAssociation.append(maxCellType)
        if maxCellType == 0:
            cellTypeColorArray.append('tab:blue')
        elif maxCellType == 1:
            cellTypeColorArray.append('tab:red')
        elif maxCellType == 2:
            cellTypeColorArray.append('tab:green')
        # elif maxCellType == 3:
        #     cellTypeColorArray.append('tab:orange')
    cellTypeAssociation = np.array(cellTypeAssociation)
    cellTypeColorArray = np.array(cellTypeColorArray)
    
    # geneIdx = sampleForDisplay['geneList'].index(geneForDisplay)
    # geneArray = np.squeeze(np.array(sampleForDisplay['geneMatrixLog2'][geneIdx, :].todense()))
    fig, ax = plt.subplots(1,1, figsize=[7,3.6])
    handles, labels = ax.get_legend_handles_labels()
    patch = mpatches.Patch(color='tab:blue', label='Slc17a7')
    handles.append(patch) 
    patch = mpatches.Patch(color='tab:red', label='Gfap')
    handles.append(patch) 
    patch = mpatches.Patch(color='tab:green', label='Gad1')
    handles.append(patch) 
    # patch = mpatches.Patch(color='tab:orange', label='Gfap')
    # handles.append(patch) 
    # print(np.sum(geneArray > minExp))
    ax.imshow(rotatedSample[1], cmap='gray_r')
    coordinatesForDisplay = rotatedSample[0][barcodeMask,:]
    print(coordinatesForDisplay.shape)
    # mask data for clusters and positive cells
    # maskedCoordinates = coordinatesForDisplay[geneArray > minExp, :]
    # clusterList = sampleForDisplay['cluster_labels'][geneArray > minExp]
    clusterMask = np.where(sampleForDisplay['cluster_labels'] == list(sampleForDisplay['cluster_region']).index(clusterForDisplay))[0]
    maskedCoordinates = coordinatesForDisplay[clusterMask, :]
    
    # maskedColors = cellTypeColorArray[geneArray > minExp]
    maskedColors = cellTypeColorArray[clusterMask]
    ax.scatter(maskedCoordinates[:,0], maskedCoordinates[:,1], c=maskedColors, linewidth=0.5, s=4)

    ax.set_xticks([])
    ax.set_yticks([])

    ax.legend(handles=handles, loc='upper left')
    if displayTitle == None:
        plt.title(f"{sampleForDisplay['sampleID']} cells positive for\n marker genes in cluster {clusterForDisplay}")
    else:
        plt.title(f"{displayTitle} cells positive for\n marker genes in cluster {clusterForDisplay}")
    plt.show()
    
displayClusterPositiveForMarkerGenesAndSelectedGene(sampleForDisplay, 'DG')