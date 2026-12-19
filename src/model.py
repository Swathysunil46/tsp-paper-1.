def build_model(input_dim, n_classes, neurons=(128,128,128), dropout=.2, learning_rate=1e-3):
    import tensorflow as tf
    x=tf.keras.Input(shape=(input_dim,)); h=x
    for n in neurons:
        h=tf.keras.layers.Dense(int(n),use_bias=False)(h); h=tf.keras.layers.BatchNormalization()(h)
        h=tf.keras.layers.Activation('relu')(h); h=tf.keras.layers.Dropout(float(dropout))(h)
    y=tf.keras.layers.Dense(n_classes,activation='softmax')(h)
    model=tf.keras.Model(x,y); model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),loss='categorical_crossentropy',metrics=['accuracy'])
    return model
