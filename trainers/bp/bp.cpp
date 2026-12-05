class signal
{
    bool store_derivative;//flag indicating if this signal is strictly for forward pass
			  //of if this signal contains derivative information and
			  //when the member functions are called derivatives should be updated
    
    float* values;
    int number_of_values;
    
    float**** derivatives;
    
    static int** network_weight_matrix_dimensions;
    static int number_of_nodes_in_network;
    
    signal(float* values, int number_of_values, bool store_derivative)
    {
        this->store_derivative = store_derivative;
        this->values = values;
        this->number_of_values = number_of_values;

	if(store_derivative)
        {  
            derivatives = new float***[number_of_values];
            for(int value_index = 0; value_index < number_of_values; value_index++)
            {
                derivatives[value_index] = new float**[number_of_nodes_in_network];
                for(int weight_matrix_index = 0; weight_matrix_index < number_of_nodes_in_network; weight_matrix_index++)
                {           
                    derivatives[value_index][weight_matrix_index] = new float*[network_weight_matrix_dimensions[weight_matrix_index][0]];
                    for(int weight_matrix_row = 0; weight_matrix_row < network_weight_matrix_dimensions[weight_matrix_index][0]; weight_matrix_row++)
                    {
                        derivatives[value_index][weight_matrix_index][weight_matrix_row] = new float[network_weight_matrix_dimensions[weight_matrix_index][1]];
                        for(int weight_matrix_column = 0; weight_matrix_column < network_weight_matrix_dimensons[weightyy_matrix_index][1]; weight_matrix_column++)
                        {
                            derivatives[value_index][weight_matrix_index][weight_matrix_row][weight_matrix_column] = 0;
                        }
                    }
                }
            }
        }
    }
    
    ~signal()
    {
        delete[] values;
        
        if(store_derivative)
        {
            for(int value_index = 0; value_index < number_of_values; value_index++)
            {
                for(int weight_matrix_index = 0; weight_matrix_index < number_of_weight_matrices_in_network; weight_matrix_index++)
                {
                    for(int weight_matrix_row = 0; weight_matrix_row < network_weight_matrix_dimensions[weight_matrix_index][0]; weight_matrix_row++)
                    {
                        delete[] derivatives[value_index][weight_matrix_index][weight_matrix_row];
                    }
                    delete[] derivatives[value_index][weight_matrix_index];
                }
                delete[] derivatives[value_index];
            }
        }
    }

    signal(const signal &signal_to_copy)//deep copy
    {
        store_derivative = signal_to_copy.store_derivative;
        
        number_of_values = signal_to_copy.number_of_values;
        values = new float[number_of_values];
       
        for(int value_index = 0; value_index < number_of_values; value_index++)
        {
            values[value_index] = signal_to_copy.values[value_index];
            
            if(store_derivative)
            {
                derivatives = new float***[number_of_values];
                for(int value_index = 0; value_index < number_of_values; value_index++)
                {
                    derivatives[value_index] = new float**[number_of_nodes_in_network];
                    for(int weight_matrix_index = 0; weight_matrix_index < number_of_weight_matrices_in_network; weight_matrix_index++)
                    {
                        derivatives[value_index][weight_matrix_index] = new float*[network_weight_matrix_dimensions[weight_matrix_index][0]];
                        for(int weight_matrix_row = 0; weight_matrix_row < network_weight_matrix_dimensions[weight_matrix_index][0]; weight_matrix_row++)
                        {
                            derivatives[value_index][weight_matrix_index][weight_matrix_row] = new float[network_weight_matrix_dimensions[weight_matrix_index][1]];
                            for(int weight_matrix_column = 0; weight_matrix_column < network_weight_matrix_dimensions[weight_matrix_index][0]; weight_matrix_column++)
                            {
                                               derivatives[value_index][weight_matrix_index][weight_matrix_row][weight_matrix_column] = 
                                signal_to_copy.derivatives[value_index][weight_matrix_index][weight_matrix_row][weight_matrix_column];
                            }
                        }
                    }
                }
            }        
        }
    }

    void pass_signal_through_node(float** node_weight_matrix, int number_of_output_values)
    {
       weighted_input_values =  
    }
};

int main()
{
    
    
    return 0; 
}
