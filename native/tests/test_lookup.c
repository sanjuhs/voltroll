/* Differential tests for the model and keyword indices. */
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct model {
    char *INPmodName;
    struct model *INPnextModel;
} INPmodel;
typedef struct { int dummy; } INPtables;
typedef struct { const char *keyword; } IFparm;
static INPmodel *modtab;
#include "vr_lookup.h"

static int match(const char *name, const char *model)
{
    size_t n = strlen(name);
    if (strncmp(model, name, n) || model[n] != '.' || !model[n+1]) return 0;
    const char *q = model+n+1;
    return strspn(q, "0123456789") == strlen(q);
}

static void compare(const char *name)
{
    /* Compare every matching candidate in original order. */
    INPmodel *p = modtab;
    for (vr_link *q = vr_bucket(name); q; q = q->next) {
        if (!match(name, q->candidate->INPmodName)) continue;
        while (p && !match(name, p->INPmodName)) p = p->INPnextModel;
        assert(p == q->candidate);
        p = p->INPnextModel;
    }
    while (p) {
        assert(!match(name, p->INPmodName));
        p = p->INPnextModel;
    }
}

int main(void)
{
    enum { N = 2048 };
    INPtables table = {0};
    INPmodel models[N];
    IFparm params[N], other[] = {{"gate"}, {"gain"}, {"gate"}};
    char names[N][64], token[64], keywords[N][32];
    vr_lookup_begin(&table);
    assert(!vr_map.heads);
    for (int i = 0; i < N; i++) {
        snprintf(names[i], sizeof(names[i]), "x%d.n:local.%s%d",
                 i % 83, i % 5 ? "" : "z", i);
        snprintf(keywords[i], sizeof(keywords[i]), "word_%d", i);
        params[i].keyword = keywords[i];
        models[i] = (INPmodel){names[i], modtab};
        modtab = models+i;
    }
    models[0].INPmodName = "x";
    models[1].INPmodName = "x.";
    models[2].INPmodName = "x.000";
    models[3].INPmodName = "x.22.01";
    for (int iter = 0; iter < 2; iter++) {
        vr_lookup_begin(&table);
        assert(vr_map.first == modtab && vr_map.table == &table);
        for (int j = 0; j < 90; j++) {
            snprintf(token, sizeof(token), "x%d.n:local", j);
            compare(token);
        }
        compare("x");
        compare("x.22");
        compare("x.222");
        compare("");
        for (int j = 0; j < N; j++)
            assert(vr_keyword(keywords[j], params, N) == &params[j]);
        assert(!vr_keyword("missing", params, N));
        assert(vr_keyword("gate", other, 3) == other);
        assert(vr_keyword("gain", other, 3) == other+1);
        assert(!vr_keyword("gain", other, 1));
        assert(!vr_keyword("Gate", other, 3));
        vr_lookup_end();
        assert(!vr_map.table && !vr_map.entries && !vr_map.heads);
        modtab = models+120;
    }
    vr_lookup_end();
    return 0;
}
