/* Added by TransitionZero for TZ-HiGHS, 2026. See FORK.md. */
/* ========================================================================= */
/* === amd_team: helper threads for AMD's long inner scans (TZ-HiGHS) ====== */
/* ========================================================================= */

/* A small team of spinning helper threads that AMD uses to split the inner
 * scans of one long supervariable list (amd_2.c, Scan 1 and Scan 2). Every
 * call of Highs_amd_team_run runs fn (ctx, t, nt) for t = 0 .. nt-1, t = 0 on
 * the calling thread, and returns when all have finished. The helpers spin
 * between calls, so the team lives only for one amd_2 call. Not part of
 * SuiteSparse AMD. */

#ifndef HIGHS_AMD_TEAM_H
#define HIGHS_AMD_TEAM_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Highs_amd_team Highs_amd_team ;

/* returns NULL if no helper thread could be started */
Highs_amd_team *Highs_amd_team_create (int helpers) ;

/* number of participants: helpers + the calling thread */
int Highs_amd_team_size (const Highs_amd_team *team) ;

void Highs_amd_team_run (Highs_amd_team *team,
    void (*fn) (void *ctx, int t, int nt), void *ctx) ;

void Highs_amd_team_destroy (Highs_amd_team *team) ;

#ifdef __cplusplus
}
#endif

#endif
