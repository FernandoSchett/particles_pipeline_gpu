// Diagnostic only. Trace the existing binary without changing its MPI call order.
#include <mpi.h>
#include <stdio.h>
#include <time.h>

static int rank = -1;
static double start;
static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void mark(const char *call, const char *event, int id, int rc)
{
    fprintf(stderr, "[PEPC %02d +%.3fs] %s #%d %s rc=%d\n",
            rank, now() - start, call, id, event, rc);
    fflush(stderr);
}

int MPI_Init(int *argc, char ***argv)
{
    start = now();
    mark("MPI_Init", "enter", 1, 0);
    int rc = PMPI_Init(argc, argv);
    if (rc == MPI_SUCCESS) PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    mark("MPI_Init", "exit", 1, rc);
    return rc;
}

#define TRACE(name, args, pass) \
    int MPI_##name args { \
        static int count; \
        int id = ++count; \
        mark(#name, "enter", id, 0); \
        int rc = PMPI_##name pass; \
        mark(#name, "exit", id, rc); \
        return rc; \
    }

TRACE(File_open, (MPI_Comm c, const char *f, int m, MPI_Info i, MPI_File *h), (c,f,m,i,h))
TRACE(File_set_view, (MPI_File h, MPI_Offset o, MPI_Datatype e, MPI_Datatype t,
                      const char *s, MPI_Info i), (h,o,e,t,s,i))
TRACE(File_read, (MPI_File h, void *b, int n, MPI_Datatype t, MPI_Status *s), (h,b,n,t,s))
TRACE(File_read_ordered, (MPI_File h, void *b, int n, MPI_Datatype t, MPI_Status *s), (h,b,n,t,s))
TRACE(File_close, (MPI_File *h), (h))
TRACE(Barrier, (MPI_Comm c), (c))
TRACE(Alltoall, (const void *a, int n, MPI_Datatype t, void *b, int m,
                 MPI_Datatype u, MPI_Comm c), (a,n,t,b,m,u,c))
TRACE(Sendrecv, (const void *a, int n, MPI_Datatype t, int d, int tag,
                 void *b, int m, MPI_Datatype u, int src, int rtag, MPI_Comm c,
                 MPI_Status *s), (a,n,t,d,tag,b,m,u,src,rtag,c,s))
TRACE(Reduce, (const void *a, void *b, int n, MPI_Datatype t, MPI_Op op,
               int root, MPI_Comm c), (a,b,n,t,op,root,c))
TRACE(Finalize, (void), ())

// Splitter discovery can perform hundreds of reductions per rank.
int MPI_Allreduce(const void *a, void *b, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c)
{
    static int count;
    int id = ++count;
    int log_call = id <= 8 || id % 100 == 0 || n > 32;
    if (log_call) mark("Allreduce", "enter", id, 0);
    int rc = PMPI_Allreduce(a,b,n,t,op,c);
    if (log_call || rc != MPI_SUCCESS) mark("Allreduce", "exit", id, rc);
    return rc;
}
