#ifndef FACTORHIGHS_CLIQUE_STACK_H
#define FACTORHIGHS_CLIQUE_STACK_H

#include <vector>

#include "ipm/hipo/auxiliary/IntConfig.h"

// Class to manage the stack of cliques when processing the elimination tree in
// serial.
//
// The stack is used as follows:
// - use init to initialize the stack, providing the max stack size. If the
//   parameter is correct, there will be no reallocation of stack during its
//   operation.
// - use setup, with the size of the clique that is being computed, to
//   initialize enough elements in the workspace. This also returns a pointer to
//   write the new clique. The workspace is simply a chunk of space at the top
//   of the stack where the new clique is being computed before being pushed in
//   the right position.
// - use getChild to obtain information about the child clique that is at the
//   top of the stack. This also returns a pointer to read the data of the child
//   clique.
// - use popChild when the top child clique is no longer needed, to move on to
//   the next one.
// - use pushWork, with the ID of supernode that is being processed, when all
//   children clique have been assembled, the dense factorization is completed,
//   and the clique in the workspace is ready to be pushed onto the stack.

namespace hipo {

class CliqueStack {
  // The stack has two parts: the bottom part grows from the start of stack_
  // upwards, the top part from the end of stack_ downwards, and the free space
  // is in between. Entries are popped in the reverse order of pushing,
  // whichever part they are on, so the last entry pushed is also the last
  // entry of its part.
  // If the children of a supernode are on one part and its workspace is built
  // on the other part, the workspace never overlaps the children and is
  // already at its final position when the children are popped: pushing it
  // needs no copy. Putting each supernode on the part given by the parity of
  // its depth in the tree achieves this for every supernode.
  std::vector<double> stack_;
  double* workspace_ = nullptr;
  Int64 worksize_ = 0;
  bool work_on_top_ = false;
  bool empty_ = true;

  // supernodes that got pushed, in order
  struct Entry {
    Int sn;
    Int64 size;
    Int64 offset;
    bool on_top;
  };
  std::vector<Entry> pushed_{};

  // end of the bottom part and start of the top part
  Int64 bottom_top_{};
  Int64 top_top_{};

 public:
  void init(Int64 size);
  // on_top selects the part of the stack of the workspace; it must be the
  // opposite of the part of the children of the supernode. If zero is false,
  // the workspace is not initialised and the caller must write all of it.
  double* setup(Int64 clique_size, bool on_top, bool zero, bool& reallocation);
  const double* getChild(Int& child_sn) const;
  void popChild();
  void pushWork(Int sn);
  bool empty() const;
};

}  // namespace hipo

// Example: sn 7 has children 5,6 (both on the bottom part) and the stack looks
// like this (b and t are the tops of the bottom and top parts):
//
// | - - - | - - - - - - - | - | b     free      t | - - - - |
// |   4   |       5       | 6 |                   |    3    |
// | - - - | - - - - - - - | - | - - - - - - - - - | - - - - |
//
// The workspace of 7 is built in the free space next to t. After children 6
// and 5 are assembled and popped, b moves back to the end of 4, and pushing 7
// only moves t to the start of the workspace:
//
// | - - - | b           free            t | - - - - - - | - - - - |
// |   4   |                               |      7      |    3    |
// | - - - | - - - - - - - - - - - - - - - | - - - - - - | - - - - |
//
// The information in pushed_ is then:
// (sn 4, bottom), (sn 3, top), (sn 7, top)

#endif