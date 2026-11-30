#pragma once

#include <iostream>
#include <string>
#include "json.hpp"
#include "../../utils/numericUtils.hpp"
#include "../../model/tensor/tensorView.hpp"
#include "../../math/matrixop.hpp"
#include "../../algorithm/attention.hpp"

#define VECTORDIM 768
#define NUM_LAYERS 12

using json = nlohmann::json;

enum class LyType : uint8_t
{
    QPROJ,
    KPROJ,
    VPROJ,
    OUT,
    FC1,
    FC2,
};

const std::vector<std::string> order = {
    ".self_attn.q_proj.weight",
    ".self_attn.q_proj.bias",
    ".self_attn.k_proj.weight",
    ".self_attn.k_proj.bias",
    ".self_attn.v_proj.weight",
    ".self_attn.v_proj.bias",
    ".self_attn.out_proj.weight",
    ".self_attn.out_proj.bias",
    ".self_attn_layer_norm.weight",
    ".self_attn_layer_norm.bias",
    ".fc1.weight",
    ".fc1.bias",
    ".fc2.weight",
    ".fc2.bias",
    ".final_layer_norm.weight",
    ".final_layer_norm.bias"};

void forwardTransformer(char *fileMap, json headerJson, uint64_t headerSize, std::vector<int> tokenIDs, TensorView *embedding);

void processOPT(char *fileMap, json headerJson, uint64_t headerSize, std::vector<int> tokenIDs)
{
    // call the embedding leyer
    const char *dataStart = fileMap + sizeof(uint64_t) + headerSize;
    json &meta = headerJson["model.decoder.embed_tokens.weight"];

    std::vector<int> offset = meta["data_offsets"];
    std::vector<int> shape = meta["shape"];

    std::vector<const uint16_t *> tEmbeddings;

    json &pMeta = headerJson["model.decoder.embed_positions.weight"];
    std::vector<int> offsetPositional = pMeta["data_offsets"];
    std::vector<int> shapePositional = pMeta["shape"];
    std::vector<const uint16_t *> tPositions;

    std::vector<float> hiddenStates;

    for (int i = 0; i < tokenIDs.size(); i++)
    {
        int tId = tokenIDs[i];
        const uint16_t *embedding = reinterpret_cast<const uint16_t *>(dataStart + offset[0] + tId * shape[1] * 2);
        tEmbeddings.push_back(embedding);

        const uint16_t *position = reinterpret_cast<const uint16_t *>(dataStart + offsetPositional[0] + (i + 2) * shapePositional[1] * 2);
        tPositions.push_back(position);

        for (int j = 0; j < VECTORDIM; j++)
        {
            float tokenValue = uint16_to_fp32(embedding[j]);
            float positionValue = uint16_to_fp32(position[j]);
            float result = tokenValue + positionValue;

            hiddenStates.push_back(result);
        }
    }

    std::cout << hiddenStates.size();

    TensorView embedding = {
        hiddenStates.data(),
        DType::FLOAT32,
        uint8_t(2),
        {tokenIDs.size(), VECTORDIM},
        {VECTORDIM, 1}};

    std::cout << "created embedding vector: {dim: " << static_cast<int>(embedding.ndim) << "}, {shape :" << embedding.shape[0] << " , " << embedding.shape[1] << "}" << std::endl;
    forwardTransformer(fileMap, headerJson, headerSize, tokenIDs, &embedding);
}

void forwardTransformer(char *fileMap, json headerJson, uint64_t headerSize, std::vector<int> tokenIDs, TensorView *embedding)
{
    std::cout << "forwardTransformer embedding vector: {dim: " << static_cast<int>(embedding->ndim) << "}, {shape :" << embedding->shape[0] << " , " << embedding->shape[1] << "}" << std::endl;

    std::string keyPrefix = "model.decoder.layers.";

    TensorView tensorlist[3]{};
    int tli = 0;

    int layer = 0;
    for (int layer = 0; layer < NUM_LAYERS; ++layer)
    {
        // TensorView *wout = nullptr;
        for (std::string step : order)
        {
            std::string layerStr = std::to_string(layer);
            std::string layerKey = keyPrefix + layerStr + step;

            json &meta = headerJson[layerKey];
            std::vector<int> offset = meta["data_offsets"];
            std::vector<int> shape = meta["shape"];
            char *dataStart = fileMap + sizeof(uint64_t) + headerSize;

            TensorView *input;
            if (layerKey.contains("q_proj") || layerKey.contains("k_proj") || layerKey.contains("v_proj"))
            {
                input = embedding;
            }

            if (layerKey.contains("weight"))
            {

                void *layerW = reinterpret_cast<void *>(dataStart + offset[0]);
                TensorView weight = {
                    layerW,
                    DType::FLOAT16,
                    shape.size(),
                    shape,
                    {shape[1], 1}};
                std::cout << "embedding shape: " << static_cast<int>(input->ndim) << "\n";
                std::cout << "weighteight shape: " << weight.shape[0] << "; " << weight.shape[1] << "\n";
                tensorlist[tli] = matmul(*input, weight);
            }

            if (layerKey.contains("bias") && tensorlist[tli].data != nullptr)
            {
                void *layerB = reinterpret_cast<void *>(dataStart + offset[0]);
                TensorView bias = {
                    layerB,
                    DType::FLOAT16,
                    2,
                    {embedding->shape[0], shape[0]},
                    {0, 1}};
                matadd(tensorlist[tli], bias, true);
                ++tli;

                // if (tli > 2)
                // {
                //     TensorView attentionResult = getAttention(tensorlist);
                // }
            }

            break;
        }
    }
}

void qproj()
{
}

// void execute(LyType lyType) {
//     switch
// }