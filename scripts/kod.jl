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
    end
    return H
end

# Zapis do pliku .data
function save_data(data, filename)
    folder = raw"C:\Users\aleks\Desktop\PWR\Kwantowe układy wielu cząstek z elementami kwantowej fizyki statystycznej\Projekt 2 Teoria macierzy losowych\data"
    filename *= ".data"
    filepath = joinpath(folder, filename)
    writedlm(filepath, data)
    println("Zapisano do pliku:")
    println(filepath)
end

####################################################################################################################
function main()
    # # zad 1
    # N_values = [100, 1000, 10000, 100000, 1000000]
    # bin_s = 0.05 # stała szerokość binu
    # bin_r = 0.01 # stała szerokość binu
    # bin_E = 1.0 # stała szerokość binu

    # for N in N_values
    #     println("\nObliczenia dla N = ", N)
    #     Random.seed!()

    #     E = losuj_punkty(N, 0.0, 100.0) # Losowanie poziomów energetycznych
    #     sort!(E) # Sortowanie poziomów w kolejności rosnącej

    #     s = gen_s(E) # Obliczanie znormalizowanych odstępów
    #     s ./= mean(s) # normalizazacja
    #     r = gen_r(s) # Obliczanie gap ratio

    #     histogram_E = gen_histogram(E, bin_E)
    #     save_data(histogram_E, "histogram_E_N$(N)_bin$(bin_E)")
    #     histogram_s = gen_histogram(s, bin_s)
    #     save_data(histogram_s, "histogram_s_N$(N)_bin$(bin_s)")
    #     histogram_r = gen_histogram(r, bin_r)
    #     save_data(histogram_r, "hist_histogram_uniform_N$(N)_bin$(bin_r)")
    # end

    # # zad 1.5
    # N_values = [100, 1000, 10000, 100000, 1000000, 10000000]
    # bin_z = 0.05
    # for N in N_values
    #     println("\nObliczenia dla N = ", N)
    #     u1 = losuj_punkty(N, 0.0, 1.0)
    #     u2 = losuj_punkty(N, 0.0, 1.0)
    #     z1 = zeros(Float64, N)
    #     z2 = zeros(Float64, N)

    #     # pętla z transforamcją Boxa_Mullera
    #     for i in 1:N
    #         while u1[i] == 0.0
    #             u1[i] = rand()
    #         end
    #         while u2[i] == 0.0
    #             u2[i] = rand()
    #         end
    #         z1[i], z2[i] = box_muller(u1[i], u2[i])
    #     end
    #     histogram_z1 = gen_histogram_Gauss(z1, bin_z)
    #     save_data(histogram_z1, "histogram_z_1_N$(N)_bin$(bin_z)")
    #     histogram_z2 = gen_histogram_Gauss(z2, bin_z)
    #     save_data(histogram_z2, "histogram_z_2_N$(N)_bin$(bin_z)")
    # end

    # # zad 2 
    # R = 1000 # Liczba realizacji
    # bin_s = 0.05
    # bin_r = 0.01 
    # #rozmiary macierzy
    # #L_values = [2, 3, 4, 7, 10, 80, 200]
    # L_values = [3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 21, 27, 33, 40, 50, 60, 75, 90, 110, 135, 165, 205, 255, 305, 370, 450, 550, 675, 825, 1000]

    # # do zapisów tablice 
    # L_r = Int[]
    # ln_L_r =  Float64[]
    # r_mean = Float64[] # Srednie r 
    # R_values = Int[] 

    # for L in L_values
    #     println("\nObliczenia dla L = ", L)
    #     #ektory zbierające wyniki ze wszystkich wyloaowaych realizacji
    #     s_all = Float64[]
    #     r_all = Float64[]

    #     #Zmijesznei liczby realizacji dal wiekszych macierzy niz 500
    #     if L > 500
    #         R = 500
    #     else
    #         R = 1000
    #     end

    #     for realizacja in 1:R
    #         H = gen_ham_GOE(L)
    #         E = eigvals(Symmetric(H))
    #         sort!(E)
    #         E = wybierz_widmo(E) # Wybór środkowych 85% widma

    #         # Obliczanie odstępów energetycznych s_i = E_{i+1} - E_i 
    #         s = gen_s(E)
    #         append!(s_all, s)
    #         # Obliczanie gap ratio
    #         if L >= 3 # żeby był choć jedej punkt
    #             r = gen_r(s)
    #             append!(r_all, r)
    #         end
    #     end
    #         #Liczenie średdniej
    #         if L >= 3
    #             push!(L_r, L)
    #             push!(ln_L_r, log(L))
    #             push!(r_mean, mean(r_all))
    #             push!(R_values, R)
    #         end
    #     # s_all ./= mean(s_all) # Normalizacja odstępów po wszystkich realizacji

    #     # histogram_s = gen_histogram(s_all, bin_s)
    #     # save_data(histogram_s, "histogram_s_GOE_L$(L)_R$(R)_bin$(bin_s)")
    #     # if L >= 3
    #     #     histogram_r = gen_histogram(r_all, bin_r)
    #     #     save_data(histogram_r, "histogram_r_GOE_L$(L)_R$(R)_bin$(bin_r)")
    #     # end
    # end
    # save_data(hcat(L_r, ln_L_r, r_mean, R_values), "r_mean_GOE")

    # zad 3 
    # R = 200 # Liczba realizacji
    # bin_s = 0.05
    # bin_r = 0.01 
    # #rozmiary macierzy
    # L_values = [20, 50, 100, 500, 1000]
    # eta_values = [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1, 2e-1, 5e-1, 1.0]

    # # do zapisów tablice 
    # L_r = Int[]
    # eta_r = Float64[]
    # ln_eta_r = Float64[]
    # r_mean = Float64[] # Srednie r 
    # R_values = Int[] 

    # for L in L_values
    #     println("\nObliczenia dla L = ", L)
    #     for eta in eta_values
    #         #ektory zbierające wyniki ze wszystkich wyloaowaych realizacji
    #         s_all = Float64[]
    #         r_all = Float64[]

    #         for realizacja in 1:R
    #             H = gen_ham_GOE(L)
    #             D = gen_ham_diagonalny(L)
    #             M = (1-eta) * D + eta * H
    #             E = eigvals(Symmetric(M))
    #             sort!(E)
    #             E = wybierz_widmo(E) # Wybór środkowych 85% widma

    #             # Obliczanie odstępów energetycznych s_i = E_{i+1} - E_i 
    #             s = gen_s(E)
    #             s ./= mean(s)
    #             append!(s_all, s)
    #             # Obliczanie gap ratio
    #             if L >= 3 # żeby był choć jedej punkt
    #                 r = gen_r(s)
    #                 append!(r_all, r)
    #             end
    #         end

    #         #Liczenie średdniej
    #         if L >= 3
    #             push!(L_r, L)
    #             push!(eta_r, eta)
    #             push!(ln_eta_r, log(eta))
    #             push!(r_mean, mean(r_all))
    #             push!(R_values, R)
    #         end

    #         # robienie histogramów dla L = 500 i kilku wybranych et
    #         if L == 500 && eta in [1e-5, 1e-4, 5e-4, 1e-2]
    #             histogram_s = gen_histogram(s_all, bin_s)
    #             save_data(histogram_s, "histogram_s_mix_L$(L)_eta$(eta)_R$(R)_bin$(bin_s)")
    #             histogram_r = gen_histogram(r_all, bin_r)
    #             save_data(histogram_r, "histogram_r_mix_L$(L)_eta$(eta)_R$(R)_bin$(bin_r)")
    #         end
    #     end
    #     save_data(hcat(L_r, eta_r, ln_eta_r, r_mean, R_values), "r_mean_mix_GOE")
    # end

    # # zad 4
    # R = 200 # Liczba realizacji
    # #rozmiary macierzy
    # #L_values = [20, 50, 100, 500, 1000]
    # L_values = [5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 400, 500, 700, 1000]
    # #eta_values = [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1, 2e-1, 5e-1, 1.0]
    # eta_values = [1.0]

    # # do zapisów tablice 
    # L_r = Int[]
    # eta_r = Float64[]
    # ln_eta_r = Float64[]
    # PR_mean = Float64[]
    # IPR_mean = Float64[]
    # R_values = Int[] 

    # for L in L_values
    #     println("\nObliczenia dla L = ", L)
    #     for eta in eta_values
    #         println("\nObliczenia dla eta = ", eta)
    #         #ektory zbierające wyniki ze wszystkich wyloaowaych realizacji
    #         PR_all = Float64[]
    #         IPR_all = Float64[]

    #         for realizacja in 1:R
    #             println("\nObliczenia dla R = ", realizacja)
    #             H = gen_ham_GOE(L)
    #             D = gen_ham_diagonalny(L)
    #             M = (1-eta) * D + eta * H
                
    #             wynik = eigen(Symmetric(M))
    #             E = wynik.values
    #             sort!(E)
    #             wektory = wynik.vectors
    #             E = wybierz_widmo(E, 0.8) # Wybór środkowych 80% widma do statystyki poziomów

    #             # Liczenie PR dla środkowych 80% widma
    #             PR = gen_PR(wektory, 0.8)
    #             IPR = 1.0 ./ PR
    #             append!(PR_all, PR)
    #             append!(IPR_all, IPR)
    #         end

    #         #Liczenie średdniej
    #         if L >= 3
    #             push!(L_r, L)
    #             push!(eta_r, eta)
    #             push!(ln_eta_r, log(eta))
    #             push!(PR_mean, mean(PR_all))
    #             push!(IPR_mean, mean(IPR_all))
    #             push!(R_values, R)
    #         end
    #     end
    #     save_data(hcat(L_r, eta_r, ln_eta_r, PR_mean, R_values), "r_PR_mean_mix_GOE")
    #     save_data(hcat(L_r, eta_r, ln_eta_r, IPR_mean, R_values), "r_PR_IPR_mean_mix_GOE")
    # end

    # zad 5
    R = 200 # Liczba realizacji
    # Rozmiary mmacierzy
    L_values = [10, 16, 19, 23, 28, 35, 40, 50, 60, 75, 90, 105, 130, 155, 190, 225, 275, 330, 400, 480, 580, 700, 850, 1000]

    #do zapisó tablice
    L_results = Int[]
    S1_mean = Float64[]
    S2_mean = Float64[]
    R_results = Int[]

    for L in L_values
        println("\nObliczenia dla L = ", L)
        S1_all = Float64[]
        S2_all = Float64[]

        for realizacja in 1:R
            println("\nObliczenia dla R = ", realizacja)
            H = gen_ham_GOE(L)
            wynik = eigen(Symmetric(H))
            wektory = wynik.vectors

            S1, S2 = gen_entropie(wektory, 0.8) # Liczenie entropii dla środkowych 80% widma
            append!(S1_all, S1)
            append!(S2_all, S2)
        end

        # Liczenie średni
        push!(L_results, L)
        push!(S1_mean, mean(S1_all))
        push!(S2_mean, mean(S2_all))
        push!(R_results, R)

        save_data(hcat(L_results, S1_mean, S2_mean, R_results),"entropie_participacyjne_GOE")
    end


    # # zad 6
    # R = 200 # Liczba realizacji
    # N_wektorow = 10
    # # Rozmiary macierzy
    # L_values = [16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 225, 289, 361, 484, 576, 729, 841, 1024]
    # #N_A = 10 # Wymiary podukładu A
    # #N_B_values = [10, 12, 14, 16, 18, 22, 25, 30, 34, 40, 46, 54, 63, 74, 86, 100] # Wymiary podukładu B

    # # do zapisu tablice
    # L_results = Int[]
    # S_ent_mean = Float64[]
    # R_results = Int[]
    # N_wektorow_results = Int[]

    # #for N_B in N_B_values
    #     #L = N_A * N_B # wymiar całego ukłądu
    # for L in L_values
    #     println("\nObliczenia dla L = ", L)
    #     N_A = isqrt(L) #Ten sam wymiar dla obu podukłądów
    #     N_B = isqrt(L)
    #     S_ent_all = Float64[]

    #     vec_min = (L - N_wektorow) ÷ 2 + 1 # wybór wektorów N_wektorów własnych ze środka widma
    #     vec_max = vec_min + N_wektorow - 1

    #     for realizacja in 1:R
    #         println("\nObliczenia dla R = ", realizacja)
    #         H = gen_ham_GOE(L)
    #         wynik = eigen(Symmetric(H))
    #         wektory = wynik.vectors

    #         # Pętla po wektorach własnych ze środka widma
    #         for i in vec_min:vec_max
    #             v = wektory[:, i]
    #             # Konstrukcja macierzy współczynników C
    #             C = zeros(Float64, N_A, N_B)
    #             for a in 1:N_A
    #                 for b in 1:N_B
    #                     C[a, b] = v[(a - 1) * N_B + b]
    #                 end
    #             end

    #             # Konstrukcja zredukowanej macierzy gęstości i wyznaczenie jej warotści wałsnych
    #             rho_A = C * C'
    #             p = eigvals(Symmetric(rho_A))

    #             # Liczenie entropii splątania
    #             S_ent = 0.0
    #             for k in eachindex(p)
    #                 if p[k] > 1e-14 # zera pomijamy albo bliskie zeru
    #                     S_ent -= p[k] * log(p[k])
    #                 end
    #             end
    #             push!(S_ent_all, S_ent)
    #         end
    #     end

    #     # Liczenie średnich
    #     push!(L_results, L)
    #     push!(S_ent_mean, mean(S_ent_all))
    #     push!(R_results, R)
    #     push!(N_wektorow_results, N_wektorow)

    #     save_data(hcat(L_results, S_ent_mean, R_results, N_wektorow_results), "entropia_splatania_GOE")
    #     #save_data(hcat(L_results, S_ent_mean, R_results, N_wektorow_results), "entropia_splatania_GOE_N_A$(N_A)_const")
    # end

end
main()