#pragma once

/*
|=======================================================================================================================
||
||                      Visited List Pool Shared
||
||  * DIRECTLY OBTAINED FROM HNSWLIB (https://github.com/nmslib/hnswlib.git)
||  * used as a shared visited list during parallel graph search
||  * handles multithreading, not initializing more arrays than necessary
||
|=======================================================================================================================
*/
#include <mutex>
#include <atomic>
#include <string.h>
#include <deque>

typedef unsigned short int vl_type;
class VisitedListShared {
 public:
    vl_type curV;
    std::atomic<vl_type> *mass;
    unsigned int numelements;

    VisitedListShared(int numelements1) {
        curV = -1;
        numelements = numelements1;
        mass = new std::atomic<vl_type> [numelements];
        for (unsigned int i = 0; i < numelements; i++) 
            mass[i] = 0;
    }

    void reset() {
        curV++;
        if (curV == 0) {
            for (unsigned int i = 0; i < numelements; i++) 
                mass[i] = 0;
            curV++;
        }
    }

    ~VisitedListShared() { delete[] mass; }
};
///////////////////////////////////////////////////////////
//
// Class for multi-threaded pool-management of VisitedListShared
//
/////////////////////////////////////////////////////////

class VisitedListSharedPool {
    std::deque<VisitedListShared *> pool;
    std::mutex poolguard;
    int numelements;

 public:
    VisitedListSharedPool(int initmaxpools, int numelements1) {
        numelements = numelements1;
        for (int i = 0; i < initmaxpools; i++)
            pool.push_front(new VisitedListShared(numelements));
    }

    VisitedListShared *getCurrentVisitedList() {
        return pool.front();
    }

    void initializeVisitedList() {
        {
            std::unique_lock <std::mutex> lock(poolguard);
            if (pool.size() == 0) {
                VisitedListShared *rez = new VisitedListShared(numelements);
                pool.push_front(rez);
            }
        }
        pool.front()->reset();
        return;
    }

    VisitedListShared *getFreeVisitedList() {
        VisitedListShared *rez;
        {
            std::unique_lock <std::mutex> lock(poolguard);
            if (pool.size() > 0) {
                rez = pool.front();
                pool.pop_front();
            } else {
                rez = new VisitedListShared(numelements);
            }
        }
        rez->reset();
        return rez;
    }

    void releaseVisitedList(VisitedListShared *vl) {
        std::unique_lock <std::mutex> lock(poolguard);
        pool.push_front(vl);
    }

    ~VisitedListSharedPool() {
        while (pool.size()) {
            VisitedListShared *rez = pool.front();
            pool.pop_front();
            delete rez;
        }
    }
};