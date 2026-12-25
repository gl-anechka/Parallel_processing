#include <signal.h>
#include <string.h>
#include <mpi.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <mpi-ext.h>

#define CHECKPOINT_INTERVAL 10
#define CHECKPOINT_MAGIC "V703CKP1"
#define HEADER_BYTES 24

#define N (2*2*2*2*2*2+2)  //66

#define  Max(a,b) ((a)>(b)?(a):(b))

#define A(i,j,k) A[((i)+2)*N*N + (j)*N + (k)]
#define B(i,j,k) B[((i)+2)*N*N + (j)*N + (k)]

double maxeps = 0.1e-7;
int itmax = 100;
double eps;
int proc_total, proc;  // рабочие процессы
int world_size, world_rank;  // общая нумерация и кол-во процессов
MPI_Comm work_comm;  // рабочий коммуникатор
MPI_Comm active_comm;  // живые процессы
int startslice, endslice, nslice;
double *A, *B;

MPI_Request recv[2], send[2];
MPI_Status stat[2];

void relax();
void resid();
void init();
void verify();
int calculate(int it, int fail_it);  // основные вычисления алгоритма
int recover(int it, int argc, char **argv, int *next_failure, int *next_reserve);  // замена процессов

void check_mpi(int err, const char *operation);  // проверка успешности mpi операции
												 // получает код и название выполняемой операции
void check_count(MPI_Status *status, MPI_Datatype datatype, int expected);  // проверка, что операция чтения/записи
																			// передала необходимо количество элементов

void write_head(MPI_File file, int it, double eps);  // запись заголовка файла контрольной точки
int read_head(MPI_File file, int *it, double *eps);  // чтение заголовка из контрольной точки
													 // возвращает 1 в случае некорректности контрольной точки, 0 иначе
void save_checkpoint(int it);  // сохраненеи контрольной точки (блокирующее) после it итерации
int restore(const char *filename, int *it);  // восстановление с контрольной точки
											 // возвращает 1, если c КТ невозможно восстановиться, 0 иначе
int restore_last_checkpoint(int *it);  // поиск последней контрольной точки для восстановления
									   // 0 - нашли точку восстановления, 1 - запуск программы с начала 


// в командной строке передаются: 
//  - кол-во резервных процессов
//  - парами: номер отказавшего процесса и номер итерации, на которой это произошло
int main(int argc, char **argv) {
	int it = 0;

	MPI_Init(&argc, &argv);
	MPI_Comm_size(MPI_COMM_WORLD, &world_size);
	MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

	active_comm = MPI_COMM_WORLD;
	MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

	int reserve_count = argc > 1 ? atoi(argv[1]) : 0;  // кол-во резервных процессов
	proc_total = world_size - reserve_count;

	if (reserve_count < 0 || proc_total < 1 || proc_total > N / 2) {
		if (world_rank == 0)
			fprintf(stderr, "Invalid number of processes\n");
		MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
	}

	// минимальная проверка аргументов командной строки
	if (argc > 1 && (argc - 2) % 2 != 0) {
		if (world_rank == 0) {
			fprintf(stderr, "Invalid argument\n");
		}
		MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
	}

	proc = world_rank < proc_total ? world_rank : -1;  // резервные процессы получают индекс -1

	// создание рабочего коммуникатора
	MPI_Comm_split(MPI_COMM_WORLD,proc >= 0 ? 0 : MPI_UNDEFINED,proc, &work_comm);

	int next_failure = 2;
	int next_reserve = proc_total;  // следующий свободные резервный процесс
	int failure_it;

	if (proc == 0) printf("===== MPI program =====\n\n");
	//MPI_Barrier(MPI_COMM_WORLD);
	//double start_time = MPI_Wtime();

	if (work_comm != MPI_COMM_NULL) {
		init();

		// восстановление при повторном запуске
		if (getenv("RESTART") != NULL) {
			it = itmax;
			if (restore_last_checkpoint(&it) != 0) {
				it = 0;
				eps = 0.;
			}
		}
	}

	do {
		failure_it = 0;
		int fail_it = next_failure < argc ? atoi(argv[next_failure + 1]) : 0;
		
		if (work_comm != MPI_COMM_NULL) {
			failure_it = calculate(it, fail_it);
		}

		MPI_Allreduce(MPI_IN_PLACE, &failure_it, 1, MPI_INT, MPI_MAX, active_comm);
		
		if (failure_it != 0)
            it = recover(failure_it, argc, argv, &next_failure, &next_reserve);
	} while (failure_it != 0);
	
	if (work_comm != MPI_COMM_NULL) {
		verify();
	}

	//MPI_Barrier(MPI_COMM_WORLD);

	//double end_time = MPI_Wtime();
	//double result_time = (end_time - start_time) * 1000;
	//if (world_rank == 0) printf("\nExecution time: %lf ms\n", result_time);

	if (work_comm != MPI_COMM_NULL) {
		free(A);
		free(B);
		MPI_Comm_free(&work_comm);
	}

	if (active_comm != MPI_COMM_WORLD) {
		MPI_Comm_free(&active_comm);
	}

	MPI_Finalize();
	return 0;
}

void init() { 
	startslice = round(((double)N / proc_total) * proc);
	endslice = round(((double)N / proc_total) * (proc + 1));
	nslice = endslice - startslice;

	A = calloc(N * N * (nslice + 4), sizeof(double));
	B = calloc(N * N * (nslice + 4), sizeof(double));

	for(int i=0; i<nslice; i++)
	{
		int global_i = i + startslice;
		for(int j=1; j<N-1; j++)
		for(int k=1; k<N-1; k++) {
			if (global_i != N-1 && global_i != 0)
				A(i,j,k) = (4. + global_i + j + k);
		}
	}
}

void relax() {
	if (proc_total > 1) {
		if (proc != 0) {
			MPI_Irecv(&A(-2,0,0), N*N*2, MPI_DOUBLE, proc-1, 0, work_comm, &recv[0]);
		}
		if (proc != proc_total - 1) {
			MPI_Isend(&A(nslice-2,0,0), N*N*2, MPI_DOUBLE, proc+1, 0, work_comm, &send[1]);
		}
		if (proc != proc_total - 1) {
			MPI_Irecv(&A(nslice,0,0), N*N*2, MPI_DOUBLE, proc+1, 1, work_comm, &recv[1]);
		}
		if (proc != 0) {
			MPI_Isend(&A(0,0,0), N*N*2, MPI_DOUBLE, proc-1, 1, work_comm, &send[0]);
		}
	

		if (proc == 0) {
			MPI_Wait(&recv[1], &stat[0]);
		} else if (proc == proc_total - 1) {
			MPI_Wait(&recv[0], &stat[1]);
		} else {
			MPI_Waitall(2, recv, stat);
		}
	}

	int local_start, local_end;

	if (proc == 0) local_start = 2;
	else local_start = 0;

	if (proc == proc_total - 1) local_end = nslice - 2;
	else local_end = nslice;

	for(int i=local_start; i<local_end; i++)
	for(int j=2; j<=N-3; j++)
	for(int k=2; k<=N-3; k++) {
		B(i,j,k) = (A(i-1,j,k)+A(i+1,j,k)+A(i,j-1,k)+A(i,j+1,k)+A(i,j,k-1)+A(i,j,k+1)+
			A(i-2,j,k)+A(i+2,j,k)+A(i,j-2,k)+A(i,j+2,k)+A(i,j,k-2)+A(i,j,k+2))/12.;
	}

	if (proc_total > 1) {
		if (proc == 0) {
			MPI_Wait(&send[1], &stat[0]);
		} else if (proc == proc_total - 1) {
			MPI_Wait(&send[0], &stat[1]);
		} else {
			MPI_Waitall(2, send, stat);
		}
	}
}

void resid() {
	int local_start, local_end;
	
	if (proc == 0) local_start = 1;
	else local_start = 0;

	if (proc == proc_total - 1) local_end = nslice - 1;
	else local_end = nslice;

	double local_eps = 0.;

	for(int i=local_start; i<local_end; i++)
	for(int j=1; j<=N-2; j++)
	for(int k=1; k<=N-2; k++) {
		double e;
		e = fabs(A(i,j,k) - B(i,j,k));         
		A(i,j,k) = B(i,j,k); 
		local_eps = Max(local_eps, e);
	}

	MPI_Allreduce(&local_eps, &eps, 1, MPI_DOUBLE, MPI_MAX, work_comm);
}

void verify()
{
	double s = 0.;
	for(int i=0; i<nslice; i++) 	{
		int global_i = i + startslice;

		for(int j=0; j<=N-1; j++)
		for(int k=0; k<=N-1; k++) {
			s += A(i,j,k)*(global_i+1)*(j+1)*(k+1)/(double)(N*N*N);
		}
	}

	double global_s = 0.;
	MPI_Reduce(&s, &global_s, 1, MPI_DOUBLE, MPI_SUM, 0, work_comm);

	if (proc == 0) printf("  S = %.6f\n", global_s);
}

int calculate(int it, int fail_it) {
	if (it > 0 && eps < maxeps) {
		return 0;
	}

	for(it++; it<=itmax; it++) {
		eps = 0.;
		relax();
		resid();
		//if (proc == 0) printf( "it=%4i   eps=%.6f\n", it, eps);

		// сохранение контрольной точки
		if (it % CHECKPOINT_INTERVAL == 0) 
			save_checkpoint(it);

		// эмуляция перезапуска
		if (getenv("TEST_CRASH") != NULL && it == 67 && proc == 1) {
			raise(SIGKILL);
		}

		// обнаружение отказа
		if (it == fail_it) {
			return it;
		}

		if (eps < maxeps) break;
	}

	return 0;
}

int recover(int it, int argc, char **argv, int *next_failure, int *next_reserve) {
	// освобождение ресурсов старого коммуникатора
	if (work_comm != MPI_COMM_NULL) {
		free(A);
		free(B);
		MPI_Comm_free(&work_comm);
	}

	MPI_Barrier(active_comm);

	// замена отказавших процессов
	while (*next_failure < argc && it == atoi(argv[*next_failure + 1])) {
		int fail_proc = atoi(argv[*next_failure]);

		if (*next_reserve >= world_size) {
			if (world_rank == 0)
				fprintf(stderr, "No available reserve processes\n");
			MPI_Abort(active_comm, EXIT_FAILURE);
		}

		if (world_rank == *next_reserve)
			printf("Failure of process %d after iteration %d, replacement: process %d\n", fail_proc, it, *next_reserve);

		if (proc == fail_proc)
			raise(SIGKILL);
		else if (world_rank == *next_reserve)
			proc = fail_proc;

		(*next_reserve)++;
		*next_failure += 2;
	}

	MPI_Barrier(active_comm);

	// убираем из коммуникатора завершившиеся процессы
	MPI_Comm new_comm;
	check_mpi(MPIX_Comm_shrink(active_comm, &new_comm), "MPIX_Comm_shrink");
	if (active_comm != MPI_COMM_WORLD) {
		MPI_Comm_free(&active_comm);
	}
	active_comm = new_comm;

	// создание нового рабочего коммуникатора
	MPI_Comm_split(active_comm, proc >= 0 ? 0 : MPI_UNDEFINED, proc, &work_comm);

	// восстановление с контрольной точки
	if (work_comm != MPI_COMM_NULL) {
		init();

		if (restore_last_checkpoint(&it) != 0) {
			it = 0;
			eps = 0.;
		}
	}

	return it;
}

void check_mpi(int err, const char *operation) {
	if (err != MPI_SUCCESS) {
		char message[MPI_MAX_ERROR_STRING];
		int length;
		MPI_Error_string(err, message, &length);  // более подробное описание ошибки
		fprintf(stderr, "Process %d: %s: %s\n", proc, operation, message);
		MPI_Abort(active_comm, EXIT_FAILURE);
	}
}

void check_count(MPI_Status *status, MPI_Datatype datatype, int expected) {
	int count;
	check_mpi(MPI_Get_count(status, datatype, &count), "MPI_Get_count");

	if (count != expected) {
		fprintf(stderr, "Process %d: expected %d elements, got %d\n", proc, expected, count);
		MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
	}
}

void write_head(MPI_File file, int it, double eps) {
	unsigned char header[HEADER_BYTES];
	int n = N;

	memcpy(header, CHECKPOINT_MAGIC, 8);
	memcpy(header + 8, &n, 4);
	memcpy(header + 12, &it, 4);
	memcpy(header + 16, &eps, 8);

	MPI_Status status;
	check_mpi(MPI_File_write_at(file, 0, header, HEADER_BYTES, MPI_BYTE, &status), "MPI_File_write_at (header)");
	check_count(&status, MPI_BYTE, HEADER_BYTES);
}

int read_head(MPI_File file, int *it, double *eps) {
	unsigned char header[HEADER_BYTES];
	
	MPI_Status status;
	if (MPI_File_read_at(file, 0, header, HEADER_BYTES, MPI_BYTE, &status) != MPI_SUCCESS) {
		fprintf(stderr, "Cannot read checkpoint header\n");
		return 1;
	}

	int count;
	if (MPI_Get_count(&status, MPI_BYTE, &count) != MPI_SUCCESS || count != HEADER_BYTES) {
		fprintf(stderr, "Cannot get checkpoint header size\n");
		return 1;
	}
	
	int n;

	if (memcmp(header, CHECKPOINT_MAGIC, 8) != 0) {
        fprintf(stderr, "Invalid checkpoint signature\n");
        return 1;
    }
	
	memcpy(&n, header + 8, 4);
	memcpy(it, header + 12, 4);
	memcpy(eps, header + 16, 8);

	if (n != N) {
		fprintf(stderr, "Invalid chackpoint parameters\n");
		return 1;
	}

	if (*it < 1 || *it > itmax) {
		fprintf(stderr, "Invalid checkpoint iteration\n");
		return 1;
	}

	return 0;
}

void save_checkpoint(int it) {
	MPI_File file;
	MPI_Status status;
	char filename[64];
	char temporary[64];

	snprintf(filename, sizeof(filename), "checkpoint_%03d.bin", it);
	snprintf(temporary, sizeof(temporary), "checkpoint_%03d.tmp", it);

	// открытие и очистка временного файла, если он существует
	check_mpi(MPI_File_open(work_comm, temporary, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file), "MPI_File_open (write)");
	check_mpi(MPI_File_set_size(file, 0), "MPI_File_set_size");
	check_mpi(MPI_Barrier(work_comm), "MPI_Barrier");

	// запись заголовка
	if (proc == 0) {
		write_head(file, it, eps);
	}

	MPI_Offset offset = HEADER_BYTES + (MPI_Offset)startslice * N * N * sizeof(double);
	int count = nslice * N * N;

	// запись массива
	check_mpi(MPI_File_write_at_all(file, offset, &A(0,0,0), count, MPI_DOUBLE, &status), "MPI_File_write_at_all");
	check_count(&status, MPI_DOUBLE, count);

	// синхронизация и закрытие файла
	check_mpi(MPI_File_sync(file), "MPI_File_sync");
    check_mpi(MPI_File_close(&file), "MPI_File_close");
    check_mpi(MPI_Barrier(work_comm), "MPI_Barrier");

	// публикация контрольной точки (переименование временного файла)
    if (proc == 0) {
        if (rename(temporary, filename) != 0) {
            fprintf(stderr, "Cannot publish checkpoint: %s\n", filename);
        } else {
            printf("Checkpoint saved: %s\n", filename);
        }
    }
}

int restore(const char *filename, int *it) {
	MPI_File file;
	MPI_Status status;
	int saved_it;
	double saved_eps;
	int error = 0;

	// открытие файла
	if (MPI_File_open(work_comm, filename, MPI_MODE_RDONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS) {
		return 1;
	}

	// чтение заголовка
	if (proc == 0) {
		MPI_Offset filesize;
		MPI_Offset expected_size = HEADER_BYTES + (MPI_Offset)N * N * N * sizeof(double);

		if (MPI_File_get_size(file, &filesize) != MPI_SUCCESS || filesize != expected_size) {
			error = 1;
		} else {
			error = read_head(file, &saved_it, &saved_eps);
		}
	}

	MPI_Bcast(&error, 1, MPI_INT, 0, work_comm);

    if (error) {
        check_mpi(MPI_File_close(&file), "MPI_File_close");
        return 1;
    }

	MPI_Offset offset = HEADER_BYTES + (MPI_Offset)startslice * N * N * sizeof(double);
	int count = nslice * N * N;

	// чтение массива
	check_mpi(MPI_File_read_at_all(file, offset, &A(0,0,0), count, MPI_DOUBLE, &status), "MPI_File_read_at_all");
	check_count(&status, MPI_DOUBLE, count);

	// закрытие файла
    check_mpi(MPI_File_close(&file), "MPI_File_close");

	// рассылка восстановленных параметров
    MPI_Bcast(&saved_it, 1, MPI_INT, 0, work_comm);
    MPI_Bcast(&saved_eps, 1, MPI_DOUBLE, 0, work_comm);

	// чтобы случайно не изменить при неудачной попытке восстановления
	*it = saved_it;
	eps = saved_eps;

    if (proc == 0)
        printf("Checkpoint restored: %s\n", filename);

    return 0;
}

int restore_last_checkpoint(int *it) {
	char filename[64];
	int last = (*it / CHECKPOINT_INTERVAL) * CHECKPOINT_INTERVAL;  // последняя сохраненная КТ

	for (int step = last; step > 0; step -= CHECKPOINT_INTERVAL) {
		snprintf(filename, sizeof(filename), "checkpoint_%03d.bin", step);
        
		if (restore(filename, it) == 0)
            return 0;
	}

	if (proc == 0)
        printf("No valid checkpoint found\n");

    return 1;
}