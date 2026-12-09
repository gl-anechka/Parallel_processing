#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 4
#define NUM_PROCS (N * N)
#define ROUTE_LEN 7

#define SEED 42

int proc_total, proc;
MPI_Request send_req = MPI_REQUEST_NULL;
MPI_Request recv_req = MPI_REQUEST_NULL;

// маршрут пересылки сообщения
const int route[ROUTE_LEN] = {0, 1, 2, 3, 7, 11, 15};

// определение положения процесса на маршруте
// если процесс в маршруте не участвует, возвращается -1
int get_route_pos(void) {
    for (int i = 0; i < ROUTE_LEN; i++) {
        if (route[i] == proc) {
            return i;
        }
    }
    return -1;
}

// подсчет размера i-й части сообщения
int part_size(int L, int b, int i) {
    int remaining = L - i * b;
    if (remaining < b) {
        return remaining;
    }
    return b;
}

// печать передаваемого сообщения отправителем и получателем
void print_message(const uint8_t *message, int L) {
    for (int i = 0; i < L; i++) {
        printf("%u ", message[i]);
    }
    printf("\n");
}

int main(int argc, char **argv)
{
    int result = EXIT_SUCCESS;

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &proc_total);
	MPI_Comm_rank(MPI_COMM_WORLD, &proc);

    // ожидается N*N процессов (по размеру транспьютерной матрицы)
    if (proc_total != NUM_PROCS) {
        if (proc == 0) {
            printf("Expected %d processes\n", NUM_PROCS);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    // длина сообщения и размер буфера задаются в аргументах командной строки
    if (argc != 3) {
        if (proc == 0) {
            printf("Expected L and b as params\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int L = atoi(argv[1]);  // длина исходного сообщения 
    int b = atoi(argv[2]);  // размер буфера
    if (L <= 0 || b <= 0 || b > L) {
        if (proc == 0) {
            printf("Expected 0 < b <= L\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int k = L / b + (L % b ? 1 : 0);  // количество частей

    int pos = get_route_pos();  // позиция процесса
    uint8_t *message = NULL;  // исходное сообщение
    uint8_t *buf[2] = {NULL, NULL};  // буфер транзитного процесса

    // выделение памяти для буферов
    if (pos == 0 || pos == ROUTE_LEN - 1) {  // отправитель или получатель
        message = malloc(L * sizeof(uint8_t));
        if (message == NULL) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    } else if (pos > 0) {  // транзитный процесс
        buf[0] = malloc(b * sizeof(uint8_t));
        buf[1] = malloc(b * sizeof(uint8_t));
        if (buf[0] == NULL || buf[1] == NULL) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    } else {  // не участвующие в пересылке процессы
        MPI_Finalize();
        return result;
    }

    // определение предыдущего и последующего процесса в маршруте
    int prev = MPI_PROC_NULL;
    int next = MPI_PROC_NULL;
    if (pos > 0) {
        prev = route[pos - 1];
    }
    if (pos < ROUTE_LEN - 1) {
        next = route[pos + 1];
    }

    // пересылка сообщения
    if (pos == 0) {  // отправитель
        srand(SEED);
        // формирование случайного исходнящего сообщения
        for (int i = 0; i < L; i++) {
            message[i] = rand() % (UINT8_MAX + 1);
        }

        for (int i = 0; i < k; i++) {
            MPI_Isend(message + i * b, part_size(L, b, i), MPI_UINT8_T, next, 0, MPI_COMM_WORLD, &send_req);
            MPI_Wait(&send_req, MPI_STATUS_IGNORE);
        }
    } else if (pos == ROUTE_LEN - 1) {  // получатель
        for (int i = 0; i < k; i++) {
            MPI_Irecv(message + i * b, part_size(L, b, i), MPI_UINT8_T, prev, 0, MPI_COMM_WORLD, &recv_req);
            MPI_Wait(&recv_req, MPI_STATUS_IGNORE);
        }

        // автоматическая проверка корректности полученного сообщения
        srand(SEED);
        int correct = 1;
        for(int i = 0; i < L; i++) {
            if (message[i] != rand() % (UINT8_MAX + 1)) {
                correct = 0;
                printf("Mismatch at position %d\n", i);
                result = EXIT_FAILURE;
                break;
            }
        }
        if (correct) {
            printf("Verification: SUCCESS\n");
        } else {
            printf("Verification: FAILED\n");
        }
    } else {  // транзитный процесс
        MPI_Irecv(buf[0], part_size(L, b, 0), MPI_UINT8_T, prev, 0, MPI_COMM_WORLD, &recv_req);
        
        for (int i = 0; i < k; i++) {
            int cur = i % 2;  // текущий буфер, 0 для четных частей, 1-й для нечетных
            int next_buf = (i + 1) % 2;

            MPI_Wait(&recv_req, MPI_STATUS_IGNORE);  // ожидание завершения приема текущей части
            MPI_Wait(&send_req, MPI_STATUS_IGNORE);  // ожидание завершения передачи предыдущей отправки
            
            // отправка текущей части
            MPI_Isend(buf[cur], part_size(L, b, i), MPI_UINT8_T, next, 0, MPI_COMM_WORLD, &send_req);
            if (i + 1 < k) {
                // прием следующей части
                MPI_Irecv(buf[next_buf], part_size(L, b, i+1), MPI_UINT8_T, prev, 0, MPI_COMM_WORLD, &recv_req);
            }
        }
        MPI_Wait(&send_req, MPI_STATUS_IGNORE);  // ожидание завершения последней отправки
    }

    free(message);
    free(buf[0]);
    free(buf[1]);
    MPI_Finalize();
    return result;
}