using Random
using DelimitedFiles
using LinearAlgebra
using Random
using Statistics

# Losowanie rozkąłd jednostajny
function losuj_punkty(N::Int, a::Real, b::Real)
    punkty = a .+ (b - a) .* rand(N)
    return punkty
end

# Obliczanie odstępów energetycznych
function gen_s(E)
    s = zeros(Float64, length(E) - 1)
    for i in 1:length(s)
        s[i] = E[i+1] - E[i]
    end
    return s
end

# Obliczanie gap ratio
function gen_r(s)
    r = zeros(Float64, length(s) - 1)
    for i in 1:length(r)
        r[i] = min(s[i], s[i+1]) / max(s[i], s[i+1])
    end
    return r
end

# Generowanie znormalizowanego histogramu
function gen_histogram(dane, bin::Real)
    N_bin = max(1, ceil(Int, maximum(dane) / bin)) # Liczba przedziałów histogramu
    s_values = (collect(1:N_bin) .- 0.5) .* bin # Środki przedziałów

    histogram = zeros(Float64, N_bin)
    for x in dane
        i = min(floor(Int, x / bin) + 1, N_bin)
        histogram[i] += 1
    end
    histogram ./= length(dane) * bin # noramalizacja
    return hcat(s_values, histogram)
end

# Wybór środkowych 85% widma energetycznego
function wybierz_widmo(E, fraction::Real)
    L = length(E)
    if L == 2
        return E
    end
    N_srodek = max(3, floor(Int, fraction * L))
    i_min = (L - N_srodek) ÷ 2 + 1
    i_max = i_min + N_srodek - 1
    return E[i_min:i_max]
end

# Liczenie PR dla środkowych 80% widma
function gen_PR(eigenvectors, fraction::Real)
    L = size(eigenvectors, 2)

    indeksy = wybierz_widmo(1:L, fraction) # Wybór środkowej części widma 80% tak wczesniej 
    eigenvectors_srodek = eigenvectors[:, indeksy]

    IPR = vec(sum(abs2.(eigenvectors_srodek).^2, dims=1)) # Liczenie IPR
    PR = 1.0 ./ IPR # LLiczenie PR
    return PR
end

# Generowanie bazy XXZ
function gen_baza_xxz(L::Int; mag=:all)
    # Rozmiar bazy w zależności od trybu
    rozmiar_pelnej_bazy = 1 << L # przesówanie bitowe jedynki w lewo o L mijesc
    if mag == :all
        liczba_stanow = rozmiar_pelnej_bazy
        sektory = 0:L #sektor zdefiniowany przez liczbę N_up w nim
    elseif mag isa Real
        N_up = L/2 + mag # N_up = (N_up+N_down)/2 + (N_up - N_down)/2 
        N_up = Int(N_up) # tka dla pewność
        liczba_stanow = binomial(L, N_up)
        sektory = N_up:N_up #sektor zdefiniowany prz liczbę N_up w nim np.3:3 -> 3
    end
    # Tworzenie baz z uwzgledeniem sektorów magnetyzacji
    baza_int = zeros(Int, liczba_stanow)
    i = 1 # bo Julia
    for N_up_sektor in sektory
        for state in 0:(rozmiar_pelnej_bazy - 1)
            if count_ones(state) == N_up_sektor
                baza_int[i] = state
                i = i + 1
            end
        end
    end
    # Odwzorowanie odworotne stan -> indeks w bazie, zapisanw jako słownik
    indeks_odwrotny = Dict{Int, Int}() # typ słownik w juli
    for (i, state) in enumerate(baza_int)
        indeks_odwrotny[state] = i
    end
    println("LICZBA STANOW: ")
    println(liczba_stanow)
    # Zamiana bazy na zapis binarny
    baza_bit = [string(state, base=2, pad=L) for state in baza_int]
    return baza_int, baza_bit, indeks_odwrotny
end

# Generowanie ham XXZ
function gen_ham_xxz(L::Int, J::Real, Delta::Real, J2::Real, g::Real, PBC::Bool, baza_int::Vector{Int}, indeks_odwrotny::Dict{Int, Int})
    #tworzenie macierzy Hamiltonianu
    ile_stanow = length(baza_int)
    H = zeros(Float64, ile_stanow, ile_stanow)

    # Liczba połączeń między sąsiednimi spinami
    liczba_polaczen = L - 1
    if PBC == true && L > 2
        liczba_polaczen += 1
    end

    #pętla po stanch
    for i in 1:length(baza_int)
        state = baza_int[i]
        #pętla po możliwych przeskokach; najbliżzsi sąsiedzi
        for bit_s in 0:(liczba_polaczen - 1)
            #struktura poąłczeń (dla PBC ostatni łączy się z pierwszym)
            if bit_s == L - 1 
                bit_t = 0
            else
                bit_t = bit_s + 1
            end
            #odczyt spinów z uzyciem bitowego and (bit&1) 0 = down, 1 = up
            spin_s = (state >> bit_s) & 1
            spin_t = (state >> bit_t) & 1

            # CZĘŚĆ DIAGONALNA
            if spin_s == spin_t
                H[i, i] += (J*Delta)/4
            else
                H[i, i] -= (J*Delta)/4
            end
            # CZĘŚĆ POZADIAGONALNA
            if spin_s != spin_t
                # Zamiana dwóch spinów przez XOR - ⊻ a to | - to or
                new_state = state ⊻ ((1 << bit_s) | (1 << bit_t))
                new_index = indeks_odwrotny[new_state] # Indeks nowego stanu w bazie
                H[new_index, i] += J / 2
            end
        end
        #pętla po możliwych przeskokach; kolejni sąsiadów
        liczba_polaczen_2 = L - 2
        if PBC == true && L > 2
            liczba_polaczen_2 = L
        end
        for bit_s in 0:(liczba_polaczen_2 - 1)
            bit_t = (bit_s + 2) % L
            spin_s = (state >> bit_s) & 1
            spin_t = (state >> bit_t) & 1
            # CZĘŚĆ DIAGONALNA
            if spin_s == spin_t
                H[i, i] += (J2 * Delta) / 4
            else
                H[i, i] -= (J2 * Delta) / 4
            end
            # CZĘŚĆ POZADIAGONALNA
            if spin_s != spin_t
                new_state = state ⊻ ((1 << bit_s) | (1 << bit_t))
                new_index = indeks_odwrotny[new_state]
                H[new_index, i] += J2 / 2
            end
        end
        #lokalne pole magnetyczne na pierwszym węźle
        spin_1 = state & 1
        H[i, i] += 0.1 * (spin_1 - 0.5)
        #lokalne pole magnetyczne na węźle L/2
        bit_srodek = div(L, 2) - 1
        spin_srodek = (state >> bit_srodek) & 1
        H[i, i] += g * (spin_srodek - 0.5)
    end
    return H
end

# Zapis do pliku .data
function save_data(data, filename)
    folder = joinpath(@__DIR__, "..", "data")
    mkpath(folder)

    filename *= ".data"
    filepath = joinpath(folder, filename)
    writedlm(filepath, data)

    println("Zapisano do pliku:")
    println(filepath)
end

####################################################################################################################
function main()
    # PARAMETRY
    L_values = [12, 14, 16]
    J = 1.0
    J2_values = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5]
    Delta = 0.75
    g_values = [0.0]
    PBC = false
    #mag = :all # ja w moimi kodzie podaje magnetyzacje, a nie m
    mag = -1

    # Macierz na średnie wartości gap ratio
    liczba_wynikow = length(L_values) * length(g_values) * length(J2_values)
    wyniki_r_mean = zeros(Float64, liczba_wynikow, 4)
    i = 1

    for L in L_values
        println("L ",L)
        #generowanie bazy może być jedna dla jednego L
        baza_int, baza_bit, indeks_odwrotny = gen_baza_xxz(L; mag=mag)
        # # Zapis bazy do pliku
        # indeksy = collect(1:length(baza_int))
        # baza_zapis = hcat(indeksy, baza_int, baza_bit)
        # filename = "baza_L$(L)_mag$(mag)"
        # save_data(baza_zapis, filename)

        for g in g_values
            println("g ",g)
            for J2 in J2_values
                println("J2 ",J2)
                H = gen_ham_xxz(L, J, Delta, J2, g, PBC, baza_int, indeks_odwrotny)
                # filename_H = "H_$(L)_J$(J)_J2$(J2)_Delta$(Delta)_g$(g)_mag$(mag)_PBC$(PBC)"
                # save_data(H, filename_H)

                energie = eigvals(Symmetric(H))
                # filename = "widmo_L$(L)_J$(J)_J2$(J2)_Delta$(Delta)_g$(g)_mag$(mag)_PBC$(PBC)"
                # save_data(energie, filename)

                # gap ratio
                # energie_srodek = wybierz_widmo(energie, 0.85)
                # s = gen_s(energie_srodek)
                s = gen_s(energie)
                r = gen_r(s)
                r = filter(isfinite, r)
                r_mean = mean(r)

                # histogram
                # bin = 0.02
                # histogram_r = gen_histogram(r, bin)

                # # filename = "gap_ratio_L$(L)_J$(J)_J2$(J2)_Delta$(Delta)_g$(g)_mag$(mag)_PBC$(PBC)"
                # # save_data(r, filename)

                # filename = "histogram_r_L$(L)_J$(J)_J2$(J2)_Delta$(Delta)_g$(g)_mag$(mag)_PBC$(PBC)_bin$(bin)"
                # save_data(histogram_r, filename)

                # Zapis średniego gap ratio do macierzy
                wyniki_r_mean[i, 1] = g
                wyniki_r_mean[i, 2] = J2
                wyniki_r_mean[i, 3] = L
                wyniki_r_mean[i, 4] = r_mean
                i += 1
                # println("Średnie gap ratio: ", r_mean)
            end
        end
    end
    # Zapis średnich wartości gap ratio po zakończeniu pętli
    filename = "gap_ratio_mean_J$(J)_Delta$(Delta)_mag$(mag)_PBC$(PBC)"
    save_data(wyniki_r_mean, filename)

end

main()