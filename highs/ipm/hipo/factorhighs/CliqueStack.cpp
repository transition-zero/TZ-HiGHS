#include "CliqueStack.h"

#include <cassert>
#include <cstring>

namespace hipo {

void CliqueStack::init(Int64 stack_size) {
  bottom_top_ = 0;
  top_top_ = stack_size;
  workspace_ = nullptr;
  worksize_ = 0;
  work_on_top_ = false;
  empty_ = false;
  pushed_.clear();

  stack_.resize(stack_size, 0.0);
}

double* CliqueStack::setup(Int64 clique_size, bool on_top, bool zero,
                           bool& reallocation) {
  // Clear workspace

  assert(!workspace_ && !worksize_);
  reallocation = false;

  if (clique_size > 0) {
    // This should not trigger reallocation, because the resize in init is done
    // with the maximum possible size of the stack.
    if (top_top_ - bottom_top_ < clique_size) {
      reallocation = true;
      const Int64 old_size = stack_.size();
      const Int64 shift = clique_size - (top_top_ - bottom_top_);
      stack_.resize(old_size + shift, 0.0);
      // move the top part to the new end of the stack
      std::memmove(&stack_[top_top_ + shift], &stack_[top_top_],
                   (old_size - top_top_) * sizeof(double));
      top_top_ += shift;
      for (Entry& e : pushed_)
        if (e.on_top) e.offset += shift;
    }

    // accessing the stack is valid only if the clique is not empty,
    // otherwise it may be out of bounds.
    work_on_top_ = on_top;
    workspace_ =
        on_top ? &stack_[top_top_ - clique_size] : &stack_[bottom_top_];
    worksize_ = clique_size;

    // initialize workspace to zero, unless the caller writes all of it
    if (zero) std::memset(workspace_, 0, worksize_ * sizeof(double));
  }

  return workspace_;
}

bool CliqueStack::empty() const { return empty_; }

const double* CliqueStack::getChild(Int& child_sn) const {
  // Get the top of the stack, in terms of supernode ID of the child and pointer
  // to its data.

  const Entry& e = pushed_.back();
  // the children must be on the other part of the stack
  assert(e.on_top != work_on_top_ || !worksize_);
  child_sn = e.sn;
  return &stack_[e.offset];
}

void CliqueStack::popChild() {
  // Remove top child from the stack. The last entry pushed is also the last
  // entry of its part of the stack.

  const Entry& e = pushed_.back();
  if (e.on_top)
    top_top_ = e.offset + e.size;
  else
    bottom_top_ = e.offset;
  pushed_.pop_back();
}

void CliqueStack::pushWork(Int sn) {
  // The workspace is already at the top of its part of the stack: record it.

  if (worksize_ > 0) {
    Int64 offset;
    if (work_on_top_) {
      top_top_ -= worksize_;
      offset = top_top_;
    } else {
      offset = bottom_top_;
      bottom_top_ += worksize_;
    }
    assert(&stack_[offset] == workspace_);

    // keep track of supernodes pushed
    pushed_.push_back({sn, worksize_, offset, work_on_top_});
  }

  worksize_ = 0;
  workspace_ = nullptr;
}

}  // namespace hipo
