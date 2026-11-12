#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include "../algorithm/minheap.hpp"
#include <iostream>
#include <print>
#include <deque>

struct PromptCharNode
{
    std::string val;
    PromptCharNode *next;
    PromptCharNode *prev;
    bool alive = true;
};

struct MergeNode
{
    std::vector<PromptCharNode *> eligibleNode;
};

void doMerge(std::deque<std::string> &mergeKeyHeap, std::unordered_map<std::string, int> &mergeRule, std::unordered_map<std::string, MergeNode> &mergeableNodeMap);

PromptCharNode *buildMergedText(std::string prompt, std::unordered_map<std::string, int> &mergeRule)
{
    if (prompt.empty())
    {
        throw std::invalid_argument("Your prompt is empty");
    }
    // iterate through all char
    std::deque<std::string> mergeKeyHeap;
    std::unordered_map<std::string, MergeNode> mergeableNodeMap;

    PromptCharNode *head = new PromptCharNode();
    PromptCharNode *traverser = head;

    // first collect all key and order for all combination in whole string
    size_t i = 0;
    while (i <= prompt.length() - 1)
    {
        // create the prompt char node along the way
        std::string val = std::string(1, prompt[i]);
        std::cout << val << std::endl;

        traverser->val = val;
        if (i == prompt.length() - 1)
        {
            ++i;
            continue;
        }
        std::string key = std::string(1, prompt[i]) + prompt[i + 1];
        if (mergeableNodeMap.contains(key) && mergeRule[key] != 0)
        {
            mergeableNodeMap[key].eligibleNode.push_back(traverser);
        }
        else if (mergeRule[key] != 0)
        {
            // set the list of mergeable nodes
            std::vector<PromptCharNode *> eligibleNodes;
            eligibleNodes.push_back(traverser);
            mergeableNodeMap[key].eligibleNode = eligibleNodes;
            mergeKeyHeap.push_back(key);
        }

        if (i < prompt.length() - 1)
        {
            traverser->next = new PromptCharNode();
            traverser->next->prev = traverser;
            traverser = traverser->next;
        }

        i++;
    }

    traverser = head;
    std::cout << "\nprinting prompts node before merging\n";
    while (traverser != nullptr)
    {
        std::cout << traverser->val << ' ';
        if (traverser->next != nullptr)
        {
            traverser = traverser->next;
        }
        else
        {
            break;
        }
    }

    for (int k = 0; k < mergeKeyHeap.size(); ++k)
    {
        std::string kk = mergeKeyHeap[k];
        std::cout << "key: " << kk;
        std::cout << " (order: " << mergeRule[kk] << "; mergeableNodeMap: ";

        for (const auto &item : mergeableNodeMap[kk].eligibleNode)
        {
            std::cout << item->val << "; ";
        }

        std::cout << ")\n";
    }

    doMerge(mergeKeyHeap, mergeRule, mergeableNodeMap);
    std::cout << "done merging\n";

    traverser = head;
    std::cout << "\nprinting prompts node after merging\n";
    while (traverser != nullptr)
    {
        std::cout << "<[" << traverser->val << "][" << traverser->alive << "]>";
        if (traverser->next != nullptr)
        {
            traverser = traverser->next;
        }
        else
        {
            break;
        }
    }

    std::cout << std::endl;

    return head;
}

void doMerge(std::deque<std::string> &mergeKeyHeap, std::unordered_map<std::string, int> &mergeRule, std::unordered_map<std::string, MergeNode> &mergeableNodeMap)
{
    // Do merge until no more mergerule exist
    while (mergeKeyHeap.size() > 0)
    {
        std::cout << "buiding min heap\n";
        // merge highest priority (iterate through MergeNode eligible node)
        buildMinHeap(mergeKeyHeap, mergeRule);
        std::string key = mergeKeyHeap.front();
        std::cout << "Starting to merge: " << key << "\n";
        for (int i = 0; i < mergeableNodeMap[key].eligibleNode.size(); i++)
        {
            PromptCharNode *charNode = mergeableNodeMap[key].eligibleNode[i];
            if (!charNode->alive)
            {
                std::cout << "DEAD NODE\n";
                continue;
            }

            if (charNode->next == nullptr)
            {
                std::cout << "NO NEXT NODE\n";
                continue;
            }

            if (key != (charNode->val + charNode->next->val))
            {
                std::cout << "skipping merge because key doesnt equal merge result\n";
                continue;
            }

            // merging
            std::cout << "merging: " << charNode->val << " and " << charNode->next->val << "\n";
            charNode->val = charNode->val + charNode->next->val;

            // clean unused node
            PromptCharNode *charnodeNext = charNode->next;
            if (charnodeNext->next != nullptr)
            {
                charnodeNext->next->prev = charNode;
                charNode->next = charnodeNext->next;
            }
            else
            {
                charNode->next = nullptr;
            }

            charnodeNext->alive = false;
            // charnodeNext = nullptr;

            // fetch new mergerule and reorder it
            // left
            if (charNode->prev != nullptr)
            {
                std::string leftKey = charNode->prev->val + charNode->val;
                int leftOrder = mergeRule[leftKey];
                if (leftOrder != 0)
                {
                    if (mergeableNodeMap.contains(leftKey))
                    {
                        mergeableNodeMap[leftKey].eligibleNode.push_back(charNode->prev);
                    }
                    else
                    {
                        mergeKeyHeap.push_back(leftKey);
                        mergeableNodeMap[leftKey].eligibleNode = {charNode->prev};
                    }
                }
            }
            // right
            if (charNode->next != nullptr)
            {
                std::string rightKey = charNode->val + charNode->next->val;
                int rightOrder = mergeRule[rightKey];
                if (rightOrder != 0)
                {
                    if (mergeableNodeMap.contains(rightKey))
                    {
                        mergeableNodeMap[rightKey].eligibleNode.push_back(charNode);
                    }
                    else
                    {
                        mergeKeyHeap.push_back(rightKey);
                        mergeableNodeMap[rightKey].eligibleNode = {charNode};
                    }
                }
            }
        }
        // pop the mergeHeapTree
        mergeableNodeMap.erase(key);
        mergeKeyHeap.pop_front();
    }
}