/* Optional indices used only during ngspice 47's main instance pass.
 * Keep the precise original keyword and model order, including duplicates.
 */
#ifndef VOLTROLL_LOOKUP_H
#define VOLTROLL_LOOKUP_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct vr_link {
    INPmodel *candidate;
    struct vr_link *next;
} vr_link;
typedef struct {
    vr_link *entries;
    vr_link **heads;
    size_t mask;
    INPmodel *first;
    INPtables *table;
    IFparm *parms;
    int count;
    int slot[4096];
} vr_lookup;
static _Thread_local vr_lookup vr_map;

static uint32_t vr_key(const char *s, size_t n)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++)
        h = (h ^ (unsigned char)s[i]) * 16777619u;
    return h;
}

void vr_lookup_end(void)
{
    free(vr_map.entries);
    free(vr_map.heads);
    memset(&vr_map, 0, sizeof(vr_map));
}

void vr_lookup_begin(INPtables *tab)
{
    INPmodel *p;
    size_t n = 0, capacity = 16;
    vr_lookup_end();
    if (!tab || !modtab) return;
    for (p = modtab; p; p = p->INPnextModel) {
        if (!p->INPmodName || ++n > (1u << 24)) return;
    }
    while (capacity < n * 2) capacity <<= 1;
    vr_map.entries = calloc(n, sizeof(vr_link));
    vr_map.heads = calloc(capacity, sizeof(vr_link *));
    if (!vr_map.entries || !vr_map.heads) {
        vr_lookup_end();
        return;
    }
    vr_map.mask = capacity - 1;
    vr_map.first = modtab;
    vr_map.table = tab;
    size_t i = n;
    for (p = modtab; p; p = p->INPnextModel)
        vr_map.entries[--i].candidate = p;
    /* The original predicate returns 2 only for token followed by a dot
     * and nonempty decimal suffix. Index by the final dot. Still call
     * model_name_match for every candidate, even for exact hash matches. */
    for (vr_link *q = vr_map.entries; q < vr_map.entries + n; ++q) {
        const char *s = q->candidate->INPmodName;
        const char *dot = strrchr(s, '.');
        if (dot) {
            size_t b = vr_key(s, (size_t)(dot-s)) & vr_map.mask;
            q->next = vr_map.heads[b];
            vr_map.heads[b] = q;
        }
    }
}

static vr_link *vr_bucket(const char *name)
{
    return vr_map.heads[vr_key(name, strlen(name)) & vr_map.mask];
}

/* Cache a single descriptor array from the built-in device registry. */
static IFparm *vr_keyword(const char *key, IFparm *list, int count)
{
    if (list != vr_map.parms || count != vr_map.count) {
        memset(vr_map.slot, 0, sizeof(vr_map.slot));
        vr_map.parms = list;
        vr_map.count = count;
        for (int i = 0; i < count; ++i) {
            const char *word = list[i].keyword;
            if (!word) continue;
            unsigned j = vr_key(word, strlen(word)) & 4095;
            while (vr_map.slot[j]) j = (j + 1) & 4095;
            vr_map.slot[j] = i + 1;
        }
    }
    unsigned j = vr_key(key, strlen(key)) & 4095;
    while (vr_map.slot[j]) {
        IFparm *p = list + (vr_map.slot[j] - 1);
        if (strcmp(key, p->keyword) == 0) return p;
        j = (j + 1) & 4095;
    }
    return NULL;
}
#endif
